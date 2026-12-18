#pragma once
#include <cstdlib>
#include <functional>
#include <span>

#include "device.hpp"
#include "gdp_core.hpp"
#include "nano.hpp"
namespace nano {
float fp8(float);
Ids best(const Vec&, size_t);
constexpr size_t dim = 3072, vocab = 262144, maxctx = 8192;
struct GDP {
  float matrix[24][64][128];
  uint16_t conv[3][3072 + 9216 + 4608];
};
struct Private {
  GDP gdp[32];
  float frontier[dim];
  uint64_t position;
};
struct Kv {
  uint8_t data[5][128];
  float scale[5];
};
struct Row {
  Kv layers[8];
};
static_assert(sizeof(Row) == 5280);
struct State {
  std::unique_ptr<Private> p = std::make_unique<Private>();
  std::vector<Row> rows;
  // Per-layer cache of this session's KV rows in layer-major form. `Row`
  // interleaves all eight sparse layers, so a layer's keys are not contiguous;
  // both the indexer scan and the quantized attention kernel need a gathered
  // table. It belongs to the session, not the engine: two slots on one engine
  // would otherwise overwrite each other's staging and read stale rows after a
  // restore.
  std::array<std::vector<Kv>, 8> indexer_rows;
  std::array<size_t, 8> indexer_valid{};
  // Bumped whenever the staged tables are invalidated, so the device-resident
  // history cache (keyed by the staging pointer) is re-uploaded after a
  // rewind or restore instead of serving rows from the previous history.
  uint64_t staging_epoch = 0;
  explicit State(size_t cap) : rows(cap) {}
  // Drop the staged rows so the next step rebuilds them from `rows`. Called
  // when the session is invalidated or restored from the cache.
  void reset_staging() {
    indexer_valid.fill(0);
    ++staging_epoch;
  }
};
struct Engine {
  // Declaration order matters: the expert slab is sized from the host memory
  // available when `Device` constructs, and building `Weights` streams all
  // 59 GiB of shards through page cache to verify their digests. Reserving the
  // slab first therefore makes the capacity depend only on the box, not on
  // whether the checkpoint happens to be resident already.
  Device gpu;
  // State round trip is per call, so one shared instance serves all sessions
  // and layers; the host `Private` stays the single authority.
  GdpCoreDevice gdp_core;
  Weights weights;
  bool grouped_experts = false;
  // Run sparse attention on the device. Faster (23x per layer) but not
  // bit-identical to the host path because device expf differs from libm exp.
  bool gpu_attention = false;
  // Run the GDP Householder recurrence on the device. Bit-identical to the
  // host path (every transcendental is host-computed; the kernel performs
  // only sequential FMAs under -ffp-contract=off; parity gate
  // `nemochonk_gdpcore`: 0/1536 outputs and 0/196608 state floats differ),
  // and 6.7x faster per layer including the state round trip.
  bool gpu_recurrence = false;
  // GDP layer constants expanded once from BF16 instead of per layer per token:
  // decay.A_log, decay.dt_bias, o_norm and the three conv1d filters. Keyed by
  // the projection prefix because the layer numbers are not contiguous.
  struct GdpConst {
    Vec a, bias, w, fq, fk, fv;
    bool ready = false;
  };
  std::unordered_map<std::string, GdpConst> gdp_const;
  // In-engine stage timers. When `profile` is set, `step` records how long each
  // stage took so a real token can be attributed directly, instead of summing
  // parts built by separate harnesses that do not run the same code path.
  bool profile = false;
  double last_gdp_ms = 0, last_sparse_ms = 0, last_moe_ms = 0;
  double last_read_ms = 0, last_write_ms = 0;
  // Inside the MoE stage, split so the 44.86 ms can be attributed against the
  // 16.8 ms the routed GEMV actually costs at this shape (tests/routed). Reset
  // by `step` at the same point the stage timers are.
  double moe_proj_ms = 0, moe_route_ms = 0, moe_quant_ms = 0;
  double moe_experts_ms = 0, moe_tail_ms = 0, moe_shared_ms = 0;
  std::vector<Block> blocks = compile(pattern);
  explicit Engine(const Path& root) : weights(root) {
    // Ship the staged-fetch dense GEMV by default: it is bit-identical to the
    // strided path (verified per shape and on the full trace) and 7% faster
    // end-to-end. NEMOCHONK_VECTOR_GEMV=0 falls back if a host shows otherwise.
    const char* v = std::getenv("NEMOCHONK_VECTOR_GEMV");
    gpu.set_vector_gemv(!v || v[0] != '0');
    // Device GDP recurrence, opt-in. Bit-identical to the host head loop
    // (parity gate `nemochonk_gdpcore`; the kernel performs only sequential
    // FMAs under -ffp-contract=off and every transcendental is host-computed).
    // NEUTRAL in-engine today: the host recurrence is already fanned across
    // the WorkerPool (~0.33 ms/layer wall), and the device path costs about
    // the same once the per-call state round trip is counted — the isolated
    // 6.7x was against a single-threaded host loop, which was not what the
    // engine ran. It stays available because it removes 24 threads of CPU
    // churn per layer from the serving pipeline, and because a
    // device-resident state mirror (eliminating the round trip) is the
    // remaining lever: the kernel alone is 0.068 ms/layer against the host's
    // parallel ~0.33.
    const char* r = std::getenv("NEMOCHONK_GPU_REC");
    gpu_recurrence = r && r[0] == '1';
  }
  void step(State&, uint32_t, const std::function<bool()>&);
  // Advance `ids.size()` tokens as one tile: layers outer, tokens inner.
  //
  // The per-token path re-reads every weight and re-launches every kernel once
  // per prompt token, so a prefill token costs a decode token. A tile runs each
  // block once for all its tokens, which amortises the weight reads, the launch
  // count and the MoE routing across the tile.
  //
  // State transitions stay strictly in token order: the GDP recurrence and the
  // KV rows for token t are computed from token t-1, exactly as `step` would,
  // so a tile of one token must be indistinguishable from one `step`.
  void prefill(State&, std::span<const uint32_t>, const std::function<bool()>&);
  // Fill the expert slab from the whole checkpoint. Call once after
  // construction: the checkpoint is still hot in page cache from verification,
  // so this is one sequential pass instead of per-token faulting.
  void preload_experts();
  Vec logits(const State&);
  Vec project(const std::string&, const Vec&);
  // Same projection for a caller that already holds the block-quantized form of
  // `x`. `quant` only rewrites its copy, and the GDP mixer projects one `x`
  // through six matrices per layer, so the caller quantizes once per layer
  // instead of six times.
  Vec project(const std::string&, const Vec&, const Vec& quantized);
  // One batched launch for projections that all read `x`; empty on any reason
  // to fall back to single calls.
  std::vector<Vec> batch(const std::vector<std::string>&, const Vec&);
  Vec gdp(GDP&, const std::string&, const Vec&, size_t);
  // The mixer, split so its six projections can be issued as one batch while
  // the rest of the block is shared verbatim with the single-call path.
  Vec gdp_single(GDP&, const std::string&, const Vec&, size_t);
  Vec gdp_rest(GDP&, const std::string&, const Vec&, size_t, Vec&, Vec&, Vec&,
               Vec&, Vec&, Vec&);
  Vec sparse(State&, int, const std::string&, const Vec&);
  Vec moe(const std::string&, const Vec&, const Vec&);
};
}  // namespace nano
