#pragma once
#include <array>
#include <functional>
#include <vector>

#include "device.hpp"
#include "nano.hpp"
namespace nano {
float fp8(float);
Ids best(const Vec&, size_t);
constexpr size_t dim = 3072, vocab = 262144, maxctx = 8192;
// The visible-token count at which the sparse layers switch from dense causal
// attention to the learned indexer. One definition, used by the engine and by
// tests that need to sit on either side of the threshold.
constexpr size_t kIndexerThreshold = 2048;

// One projection of a shared activation. `rounded` applies the engine's rule of
// rounding every non-router, non-head output to BF16.
struct ProjectionSpec {
  const void* w;
  const void* scale;  // nullptr: pre-scaled BF16 weight, activation unquantized
  size_t rows, cols;
  bool rounded = true;
};

// Batched projection of one activation shared by every job. `x` holds
// `lanes * cols` floats, one activation per lane, and each job returns
// `lanes * rows` floats ordered [lane][row]. The activation is uploaded once
// and all mat-vecs are submitted as a single launch with one result download.
// Each returned row is bit-identical to the same projection issued through
// `Device::dense` because the per-row accumulation order is unchanged.
//
// Quantization is decided per job, not per group: a member with a scale table
// sees the engine's quantized activation while an unscaled member sees the raw
// one, exactly as `Engine::project` would. Throws before touching device state
// if a shape or scale table disagrees with `x`.
std::vector<Vec> project_shared(Device&, const std::vector<ProjectionSpec>&,
                                const Vec& x, size_t lanes = 1);

// The engine's per-32 activation quantization. One definition, shared by the
// scalar and batched projection paths so a dispatch change cannot alter the
// quantization point.
Vec quantize_activation(const Vec& x);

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
  explicit State(size_t cap) : rows(cap) {}
};
struct Engine {
  // Opt-in switches for paths that are not qualified for default dispatch.
  // The scalar path stays the default and is the rollback.
  struct Options {
    bool batched_gdp = false;  // one launch for the six GDP projections
    // Width of a prefill tile. 1 keeps the scalar one-token-at-a-time path.
    // Above 1, every dense projection of the tile is submitted as one tiled
    // launch over that many tokens, sharing each weight read.
    size_t prefill_tile = 1;
    DeviceConfig device;  // bounded resources for tests
  };
  Weights weights;
  Device gpu;
  Options options;
  std::vector<Block> blocks = compile(pattern);
  explicit Engine(const Path& root) : Engine(root, Options{}) {}
  Engine(const Path& root, const Options& o)
      : weights(root), gpu(o.device), options(o) {}
  void step(State&, uint32_t, const std::function<bool()>&);
  // Consume `tokens` in tiles of at most options.prefill_tile. The default
  // options keep the scalar one-token path; a tile above one runs the
  // layer-major schedule (`tile`) so every dense projection of a layer reads
  // its weights once for the whole tile.
  void prefill(State&, std::span<const uint32_t>, const std::function<bool()>&);
  Vec logits(const State&);
  Vec project(const std::string&, const Vec&);
  ProjectionSpec spec(const std::string&) const;
  Vec gdp(GDP&, const std::string&, const Vec&, size_t);
  Vec sparse(State&, int, const std::string&, const Vec&);
  Vec moe(const std::string&, const Vec&, const Vec&);

private:
  // Layer-major tile of `st.p->position + n` tokens. See engine.cpp.
  void tile(State&, std::span<const uint32_t>, const std::function<bool()>&);
};
}  // namespace nano
