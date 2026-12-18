#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

#include "engine.hpp"
using namespace nano;
void require(bool v, const char* what = "numeric contract failed") {
  if (!v)
    throw std::runtime_error(what);
}
namespace {
// Deterministic small-activation fixture; no model weights involved.
Vec fill(size_t n, unsigned seed) {
  Vec v(n);
  unsigned s = seed;
  for (auto& x : v) {
    s = s * 1103515245u + 12345u;
    x = float(int((s >> 16) & 1023) - 512) / 517.f;
  }
  return v;
}
// Round-to-nearest-even BF16 of a float, re-expressed as a float, matching the
// engine's `bf`.
float bf_round(float f) {
  auto u = std::bit_cast<uint32_t>(f);
  return std::bit_cast<float>(
      uint32_t(uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16)) << 16);
}
// Synthetic weights as the real ops consume them: raw BF16 **words**. A float
// buffer would upload different bytes than the device expects and the test
// would be comparing two identical misreads.
std::vector<uint16_t> bf16_words(size_t n, unsigned seed) {
  Vec h = fill(n, seed);
  std::vector<uint16_t> out(n);
  for (size_t i = 0; i < n; i++) {
    auto u = std::bit_cast<uint32_t>(h[i]);
    out[i] = uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16);
  }
  return out;
}
// A finite BF16 word for the GDP convolution ring. Arbitrary uint16 patterns
// land in the NaN/Inf exponent range, which would make every comparison
// vacuous.
uint16_t bf16_word(float f) {
  return std::bit_cast<uint16_t>(
      uint16_t(std::bit_cast<uint32_t>(bf_round(f)) >> 16));
}
// Production-shaped device with a bounded expert slab: the dense cache stays
// unbounded (as in the engine) while the slab is small, so a test never
// reserves the 40 GiB model slab.
DeviceConfig production_like() {
  DeviceConfig c;
  c.slab_bytes = 1u << 20;
  return c;
}
// A batch must be bit-identical to the scalar path for every supported job
// shape. This is the D1 contract: one engine truth, one arithmetic order.
void batch_matches_scalar() {
  const DeviceConfig cfg{4u << 20, 64u << 20, 8u << 20};
  Device gpu(cfg);
  // A test device reserves only what the config asks for, never the model-sized
  // production slab.
  require(gpu.counters().allocated_bytes <= (4u << 20) + (1u << 16),
          "config ctor must respect the slab bound");
  gpu.reset_counters();
  // Dense jobs of distinct sizes, one with block scales, one expert job.
  const size_t dw = 96, dc = 64;
  auto dense = bf16_words(dw * 4 * dc, 7);
  Vec scales;  // 4 rows x 64 cols -> n = 256, so 8 groups
  auto dense2 = bf16_words(3 * 128, 11);
  scales.resize(3 * 128 / 32);
  for (size_t i = 0; i < scales.size(); i++)
    scales[i] = 0.25f * float(i % 5 + 1);
  const size_t ew = 10, ec = 64;  // packed E2M1: cols/2 bytes per row
  std::vector<uint8_t> packed(ew * ec / 2);
  for (size_t i = 0; i < packed.size(); i++)
    packed[i] = uint8_t((i * 37) & 0xFF);
  std::vector<uint8_t> escale(ew * ec / 32);
  for (size_t i = 0; i < escale.size(); i++)
    escale[i] = uint8_t(124 + (i % 3));

  auto x1 = fill(dc, 1), x2 = fill(128, 2), x3 = fill(ec, 3);
  // The scaled matrix is pre-quantized per 32-element block, exactly like the
  // engine's `qscale_weight` companion, so both paths see the same operands.
  auto d2 = dense2;
  for (size_t i = 0; i < d2.size(); i++) {
    float s = scales[i / 32];
    float v = std::bit_cast<float>(uint32_t(d2[i]) << 16);
    d2[i] = std::bit_cast<uint16_t>(
        uint16_t(std::bit_cast<uint32_t>(s == 0 ? 0 : fp8(v / s) * s) >> 16));
  }
  GemvJob j0{dense.data(), nullptr, x1.data(), dw, dc, false};
  GemvJob j1{d2.data(), scales.data(), x2.data(), 3, 128, false};
  GemvJob j2{packed.data(), escale.data(), x3.data(), ew, ec, true};
  std::vector<GemvJob> jobs{j0, j1, j2};
  auto got = gpu.gemv(jobs);
  require(got.size() == 3, "job count");
  // Empty batch: no launch, no copy, no allocation.
  gpu.reset_counters();
  require(gpu.gemv({}).empty(), "empty batch");
  require(gpu.counters().launches == 0 && gpu.counters().d2h_calls == 0,
          "empty batch must not launch");
  require(gpu.counters().allocations == 0, "empty batch must not allocate");
  // Single job, then each job of the mixed batch, must agree bit-for-bit.
  gpu.reset_counters();
  auto one = gpu.gemv({jobs[0]});
  require(one.size() == 1 && one[0].size() == dw, "single job shape");
  require(gpu.counters().launches == 1 && gpu.counters().d2h_calls == 1,
          "one launch and one download per call");
  require(one[0] == got[0], "mixed batch row 0");
  require(gpu.dense(dense.data(), nullptr, dw, x1) == got[0], "dense parity");
  require(gpu.dense(d2.data(), scales.data(), 3, x2) == got[1],
          "scaled dense parity");
  require(gpu.expert(packed.data(), escale.data(), ew, x3) == got[2],
          "packed parity");
  // Steady state: warm caches once, then no allocation and no growth.
  gpu.reset_counters();
  (void)gpu.gemv(jobs);
  require(gpu.counters().allocations == 0, "steady state reallocated");
  // Repeated input is uploaded once per call: six jobs must cost roughly one
  // activation upload plus per-job metadata, not six activations.
  gpu.reset_counters();
  std::vector<GemvJob> shared(6, jobs[0]);
  (void)gpu.gemv(shared);
  require(gpu.counters().h2d_bytes <= dc * 4 + 9 * 6 * size_t(sizeof(int)),
          "repeated input must be deduplicated");
  require(gpu.counters().launches == 1, "one launch for six jobs");
  auto six = gpu.gemv(shared);
  for (auto& r : six)
    require(r == got[0], "repeated job ordering");
  // Unequal input addresses with equal contents, and outputs land in order.
  auto x1b = x1;
  jobs[0].x = x1b.data();
  auto moved = gpu.gemv(jobs);
  require(moved == got, "unequal input addresses");
  // Growth, shrink and re-growth on one device.
  Vec big_x = fill(3072, 9);
  auto big_w = bf16_words(4 * 3072 * 3072, 13);
  Vec big_y =
      gpu.gemv({{big_w.data(), nullptr, big_x.data(), 4, 3072, false}})[0];
  require(big_y.size() == 4, "growth");
  require(gpu.gemv({{jobs[0]}})[0] == got[0], "shrink");
  require(gpu.gemv({{big_w.data(), nullptr, big_x.data(), 4, 3072,
                     false}})[0] == big_y,
          "re-growth");
  std::cout << "batch parity, dedup and growth checks passed\n";
}
// Bad shapes and scales are rejected before any device state changes, and the
// device stays usable afterwards.
void batch_rejects() {
  const DeviceConfig cfg{1u << 20, 8u << 20, 1u << 20};
  Device gpu(cfg);
  std::vector<uint16_t> w = bf16_words(4 * 64, 3);
  Vec x = fill(64, 4);
  auto good = gpu.gemv({{w.data(), nullptr, x.data(), 4, 64, false}});
  auto rejects = [&](GemvJob j, const char* what) {
    bool threw = false;
    try {
      (void)gpu.gemv({j});
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, what);
  };
  rejects({w.data(), nullptr, x.data(), 0, 64, false}, "zero rows");
  rejects({w.data(), nullptr, x.data(), 4, 0, false}, "zero cols");
  // Scale table for n = 4x64 = 256 must be 8 floats; 3 is a lie.
  Vec short_scales(3, 1.f);
  rejects({w.data(), short_scales.data(), x.data(), 4, 64, false, 3},
          "truncated scales");
  // Input length cannot be validated from a bare pointer, so the contract is
  // documented: `x` must hold `cols` floats. Only shape/scale metadata is
  // checked here.
  // Packed tables must have an even column count.
  std::vector<uint8_t> p(64);
  std::vector<uint8_t> ps(8, 120);
  Vec odd = fill(63, 5);
  rejects({p.data(), ps.data(), odd.data(), 2, 63, true, 8}, "odd packed cols");
  // A scale table whose declared length disagrees with the packed shape is
  // also rejected before mutation. 2x64 needs 4 E8M0 bytes.
  Vec even = fill(64, 6);
  rejects({p.data(), ps.data(), even.data(), 2, 64, true, 3},
          "truncated packed scales");
  require(gpu.gemv({{w.data(), nullptr, x.data(), 4, 64, false}}) == good,
          "device usable after rejection");
  std::cout << "batch rejection checks passed\n";
}
// Same six projections, same shapes and same shared activation as one real GDP
// layer, but with synthetic weights: this is the arithmetic and dispatch
// contract for the GDP pack, executable with no model resident. The real-weight
// parity run (`--gdp`) needs an isolated window because it maps and hashes the
// whole checkpoint.
void gdp_shape_parity() {
  // q, k, v, gate, decay, beta rows for layers.0.attention, cols = dim.
  const std::vector<size_t> rows{3072, 9216, 4608, 1536, 24, 72};
  const size_t cols = 3072;
  const DeviceConfig cfg{1u << 20, 512u << 20, 8u << 20};
  Device gpu(cfg);
  std::vector<std::vector<uint16_t>> weights;
  std::vector<ProjectionSpec> specs;
  for (size_t i = 0; i < rows.size(); i++) {
    weights.push_back(bf16_words(rows[i] * cols, 17 + unsigned(i)));
    specs.push_back(
        ProjectionSpec{weights.back().data(), nullptr, rows[i], cols});
  }
  Vec x = fill(cols, 41);
  auto batched = project_shared(gpu, specs, x);
  require(batched.size() == rows.size(), "gdp batch width");
  for (size_t i = 0; i < rows.size(); i++) {
    // The scalar path is the control: one GEMV plus the engine's BF16 rounding.
    Vec want = gpu.dense(specs[i].w, nullptr, rows[i], x);
    for (float& v : want)
      v = bf_round(v);
    require(want == batched[i], "gdp-shape row differs from the scalar path");
    require(std::all_of(batched[i].begin(), batched[i].end(),
                        [](float v) { return std::isfinite(v); }),
            "gdp-shape row is not finite");
  }
  // One launch, one download, one activation upload for the whole group.
  gpu.reset_counters();
  (void)project_shared(gpu, specs, x);
  require(gpu.counters().launches == 1, "gdp shape: one projection launch");
  require(gpu.counters().d2h_calls == 1, "gdp shape: one result download");
  std::cout << "GDP-shape batch parity passed (6 projections, "
            << gpu.counters().h2d_bytes << " H2D bytes, 1 launch)\n";
}
// A group that mixes scaled and unscaled members must keep each member's own
// quantization domain: the scaled member sees the quantized activation, the
// unscaled member the raw one. Quantizing the whole group would silently change
// the unscaled projections, which is exactly what the GDP pack must not do.
void mixed_domain_parity() {
  const DeviceConfig cfg{1u << 20, 64u << 20, 8u << 20};
  Device gpu(cfg);
  const size_t cols = 128, rows = 8;
  auto w_scaled = bf16_words(rows * cols, 31);
  auto w_raw = bf16_words(rows * cols, 32);
  Vec scales(rows * cols / 32);
  for (size_t i = 0; i < scales.size(); i++)
    scales[i] = 0.125f * float(i % 4 + 1);
  // Pre-quantize the scaled matrix exactly as `stage_dense` will.
  for (size_t i = 0; i < w_scaled.size(); i++) {
    float s = scales[i / 32];
    float v = std::bit_cast<float>(uint32_t(w_scaled[i]) << 16);
    w_scaled[i] =
        uint16_t(std::bit_cast<uint32_t>(s == 0 ? 0 : fp8(v / s) * s) >> 16);
  }
  // A deliberately skewed activation, so the quantized and raw inputs differ
  // materially and a wrong domain decision changes the result.
  Vec x(cols);
  for (size_t i = 0; i < cols; i++)
    x[i] = (i % 7 == 0 ? 40.f : 0.05f) * float(int(i % 5) - 2);
  // Compare unrounded sums: the BF16 output rounding can hide a few-ulp input
  // difference, and the point of the test is the quantization domain.
  auto got = project_shared(
      gpu,
      {ProjectionSpec{w_scaled.data(), scales.data(), rows, cols, false},
       ProjectionSpec{w_raw.data(), nullptr, rows, cols, false}},
      x);
  auto want_scaled =
      gpu.dense(w_scaled.data(), scales.data(), rows, quantize_activation(x));
  auto want_raw = gpu.dense(w_raw.data(), nullptr, rows, x);
  require(got[0] == want_scaled, "mixed group: scaled member not quantized");
  require(got[1] == want_raw, "mixed group: unscaled member was quantized");
  // Prove the two domains actually differ here, so the assertions above are not
  // satisfied by a coincidence.
  auto wrong = gpu.dense(w_raw.data(), nullptr, rows, quantize_activation(x));
  require(wrong != want_raw,
          "mixed group: fixture cannot distinguish the two domains");
  require(got[1] != wrong, "mixed group: unscaled member was quantized");
  std::cout << "mixed quantization-domain parity passed\n";
}
// A tiled projection must be bit-identical to the same lanes issued as
// separate GEMVs. This is the contract true batched prefill rests on: width
// reuses one weight read, it never changes arithmetic.
void tiled_parity() {
  const DeviceConfig cfg{1u << 20, 512u << 20, 32u << 20};
  Device gpu(cfg);
  const size_t rows = 256, cols = 768, lanes = 16;
  auto w = bf16_words(rows * cols, 23);
  // `lanes` distinct lane activations, packed back to back in one buffer.
  Vec xs(lanes * cols);
  for (size_t l = 0; l < lanes; l++) {
    Vec one = fill(cols, 50 + unsigned(l));
    std::copy(one.begin(), one.end(), xs.begin() + l * cols);
  }
  // Reference: one GEMV per lane through the unchanged scalar entry point.
  std::vector<Vec> want;
  for (size_t l = 0; l < lanes; l++) {
    Vec lane(xs.begin() + l * cols, xs.begin() + (l + 1) * cols);
    want.push_back(gpu.dense(w.data(), nullptr, rows, lane));
  }
  for (size_t width : {1, 2, 3, 8, 16}) {
    Device tmp(cfg);
    auto got = tmp.gemv(
        {GemvJob{w.data(), nullptr, xs.data(), rows, cols, false, 0, width}});
    require(got.size() == 1 && got[0].size() == rows * width,
            "tiled output size");
    for (size_t l = 0; l < width; l++)
      for (size_t r = 0; r < rows; r++) {
        const float a = got[0][l * rows + r], b = want[l][r];
        if (a != b) {
          std::cerr << "tile width " << width << " lane " << l << " row " << r
                    << ": " << a << " != " << b << "\n";
          throw std::runtime_error("tiled row differs from the per-lane GEMV");
        }
      }
  }
  // Tiled expert jobs must obey the same rule.
  const size_t erows = 4, ecols = 128;
  std::vector<uint8_t> packed(erows * ecols * 2 / 2);
  for (size_t i = 0; i < packed.size(); i++)
    packed[i] = uint8_t((i * 61) & 0xFF);
  std::vector<uint8_t> es(erows * ecols * 2 / 32);
  for (size_t i = 0; i < es.size(); i++)
    es[i] = uint8_t(123 + (i % 4));
  std::vector<Vec> ew;
  for (size_t l = 0; l < 4; l++) {
    Vec lane = fill(ecols * 2, 70 + unsigned(l));
    ew.push_back(gpu.expert(packed.data(), es.data(), erows, lane));
  }
  Vec exs(4 * ecols * 2);
  for (size_t l = 0; l < 4; l++) {
    Vec lane = fill(ecols * 2, 70 + unsigned(l));
    std::copy(lane.begin(), lane.end(), exs.begin() + l * ecols * 2);
  }
  Device tmp(cfg);
  auto eg = tmp.gemv({GemvJob{packed.data(), es.data(), exs.data(), erows,
                              ecols * 2, true, size_t(es.size()), 4}});
  for (size_t l = 0; l < 4; l++)
    require(
        std::equal(eg[0].begin() + l * erows, eg[0].begin() + (l + 1) * erows,
                   ew[l].begin(), ew[l].end()),
        "tiled expert row differs from the per-lane GEMV");
  // A tile larger than the scratch cap is refused, not silently truncated.
  Device tiny(DeviceConfig{1u << 20, 512u << 20, 8u << 10});
  bool threw = false;
  try {
    (void)tiny.gemv(
        {GemvJob{w.data(), nullptr, xs.data(), rows, cols, false, 0, lanes}});
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "tile exceeding the scratch cap must be refused");
  // A width that fits the same cap still runs, so the limit is a size check and
  // not a switch that disables tiling outright.
  Device small(DeviceConfig{1u << 20, 512u << 20, 64u << 10});
  auto ok = small.gemv(
      {GemvJob{w.data(), nullptr, xs.data(), rows, cols, false, 0, 4}});
  require(ok.size() == 1 && ok[0].size() == rows * 4,
          "tile within the scratch cap must run");
  std::cout << "tiled projection parity passed\n";
}
// Real-weight GDP parity: one engine, both dispatch modes. The convolution ring
// starts from finite representative BF16 words across every channel, so the
// comparison exercises the projections and the ordered scan rather than NaN
// propagation.
void gdp_batch_parity(const Path& root) {
  Engine engine(root, Engine::Options{false, 1, production_like()});
  Vec x(dim);
  for (size_t i = 0; i < dim; i++)
    x[i] = float(int(i % 29) - 14) / 11.f;
  // Distinct, finite histories: every channel of every tap is a representative
  // BF16 value, so the convolution tails, decay, beta and the three dependent
  // deltas all see real arithmetic.
  GDP a{}, b{};
  for (int k = 0; k < 3; k++)
    for (size_t i = 0; i < 3 * dim; i++) {
      float v = float(int((i * 7 + k * 131) % 61) - 30) / 97.f;
      a.conv[k][i] = b.conv[k][i] = bf16_word(v);
    }
  const size_t pos = 5;
  engine.options.batched_gdp = false;
  engine.gpu.reset_counters();
  Vec ya = engine.gdp(a, "layers.0.attention.", x, pos);
  const DeviceCounters ca = engine.gpu.counters();
  engine.options.batched_gdp = true;
  engine.gpu.reset_counters();
  Vec yb = engine.gdp(b, "layers.0.attention.", x, pos);
  const DeviceCounters cb = engine.gpu.counters();
  require(ya.size() == dim && yb.size() == dim, "gdp output width");
  require(std::all_of(ya.begin(), ya.end(),
                      [](float v) { return std::isfinite(v); }),
          "scalar GDP output is not finite");
  require(ya == yb, "batched GDP output differs from the scalar control");
  require(std::memcmp(a.matrix, b.matrix, sizeof(a.matrix)) == 0,
          "batched GDP recurrence state differs");
  require(std::memcmp(a.conv, b.conv, sizeof(a.conv)) == 0,
          "batched GDP convolution ring differs");
  for (int h = 0; h < 24; h++)
    for (int r = 0; r < 64; r++)
      for (int i = 0; i < 128; i++)
        require(std::isfinite(b.matrix[h][r][i]),
                "batched GDP recurrence state is not finite");
  // Six input projections plus `wo` collapse to two launches on the batched
  // path; the scalar control keeps one launch per projection.
  require(cb.launches + 5 <= ca.launches,
          "batched GDP did not reduce launches");
  std::cout << "GDP batched parity: launches " << ca.launches << " -> "
            << cb.launches << ", downloads " << ca.d2h_calls << " -> "
            << cb.d2h_calls << "\n";
}
// Layer-major prefill must compute exactly what repeated scalar steps compute.
// One engine serves both paths, so the ~1 GiB of GDP/sparse/dense weights is
// uploaded once and the two runs differ only in dispatch.
void prefill_tile_parity(const Path& root) {
  Engine engine(root, Engine::Options{false, 1, production_like()});
  State a(64), b(64);
  // Distinct synthetic token IDs; the schedule only needs valid IDs.
  Ids ids;
  for (int i = 0; i < 11; i++)
    ids.push_back(uint32_t(1000 + i * 37));
  auto scalar_run = [&](State& st, std::span<const uint32_t> tokens) {
    engine.options.prefill_tile = 1;
    engine.options.batched_gdp = false;
    for (auto id : tokens)
      engine.step(st, id, {});
  };
  scalar_run(a, ids);
  // Tiled with the batched GDP pack actually enabled, so the parity claim
  // covers both opt-in paths at once.
  engine.options.prefill_tile = 8;
  engine.options.batched_gdp = true;
  engine.prefill(b, ids, {});
  require(a.p->position == b.p->position, "prefill position differs");
  require(std::memcmp(a.p->frontier, b.p->frontier, sizeof(a.p->frontier)) == 0,
          "prefill frontier differs");
  require(std::memcmp(a.p->gdp, b.p->gdp, sizeof(a.p->gdp)) == 0,
          "prefill GDP state differs");
  for (size_t r = 0; r < ids.size(); r++)
    require(std::memcmp(a.rows[r].layers, b.rows[r].layers,
                        sizeof(a.rows[r].layers)) == 0,
            "prefill KV row differs");
  require(engine.logits(a) == engine.logits(b), "prefill logits differ");
  require(std::all_of(b.p->frontier, b.p->frontier + dim,
                      [](float v) { return std::isfinite(v); }),
          "prefill frontier is not finite");
  // Arbitrary split points over a nonzero prefix, including a remainder that
  // does not divide evenly by the tile width.
  for (size_t split : {1u, 3u, 8u, 10u})
    for (size_t width : {2u, 3u, 8u}) {
      State e(64), f(64);
      scalar_run(e, ids);
      engine.options.prefill_tile = width;
      engine.options.batched_gdp = true;
      engine.prefill(f, std::span<const uint32_t>(ids).first(split), {});
      engine.prefill(f, std::span<const uint32_t>(ids).subspan(split), {});
      require(f.p->position == ids.size(), "split prefill position differs");
      require(
          std::memcmp(e.p->frontier, f.p->frontier, sizeof(e.p->frontier)) == 0,
          "split prefill frontier differs");
      require(std::memcmp(e.p->gdp, f.p->gdp, sizeof(e.p->gdp)) == 0,
              "split prefill GDP state differs");
      for (size_t r = 0; r < ids.size(); r++)
        require(std::memcmp(e.rows[r].layers, f.rows[r].layers,
                            sizeof(e.rows[r].layers)) == 0,
                "split prefill KV row differs");
    }
  // A zero-length prefill must not mutate state.
  engine.options.prefill_tile = 8;
  auto before = b.p->position;
  engine.prefill(b, {}, {});
  require(b.p->position == before, "empty prefill advanced the state");
  // Cancel before the first token leaves the state untouched.
  State c(64);
  bool stop = true;
  bool threw = false;
  try {
    engine.prefill(c, ids, [&] { return stop; });
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw && c.p->position == 0, "cancelled prefill mutated state");
  // A cancel that fires *inside* a tile (the per-layer and per-token checks)
  // must still publish nothing: the position is only written once the whole
  // tile has succeeded, so a partial tile is never visible.
  State partial(64);
  int fired = 0;
  threw = false;
  try {
    engine.prefill(partial, ids, [&] { return ++fired > 3; });
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw && partial.p->position == 0,
          "mid-tile cancellation published a partial position");
  // A cancel that fires at the next tile boundary commits exactly the completed
  // tile: the predicate observes the committed position.
  State d(64);
  threw = false;
  try {
    engine.prefill(d, ids, [&] { return d.p->position > 0; });
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw && d.p->position == 8,
          "tile-boundary cancellation did not commit exactly one tile");
  // Layer-major execution must actually collapse launches: a tile of n tokens
  // submits one projection launch per layer projection, not n. Count the dense
  // projection launches of the same tokens through both paths.
  {
    State e(64), f(64);
    engine.options.prefill_tile = 1;
    engine.options.batched_gdp = false;
    engine.gpu.reset_counters();
    for (auto id : ids)
      engine.step(e, id, {});
    const size_t scalar_launches = engine.gpu.counters().launches;
    engine.options.prefill_tile = 8;
    engine.options.batched_gdp = true;
    engine.gpu.reset_counters();
    engine.prefill(f, ids, {});
    const size_t tile_launches = engine.gpu.counters().launches;
    require(tile_launches < scalar_launches,
            "layer-major tile did not reduce projection launches");
    std::cout << "tile launches: scalar " << scalar_launches << " -> tiled "
              << tile_launches << " for " << ids.size() << " tokens\n";
  }
  // A tile that crosses the indexer threshold must build the indexer query path
  // exactly as the scalar schedule does. Position 2,047 with an identical (all
  // zero) visible history on both sides makes the two runs comparable without
  // paying for 2,047 real prompt tokens.
  {
    State e(8192), f(8192);
    e.p->position = f.p->position = kIndexerThreshold - 1;
    std::memset(e.p->gdp, 0, sizeof(e.p->gdp));
    std::memset(f.p->gdp, 0, sizeof(f.p->gdp));
    std::memset(e.rows.data(), 0, sizeof(Row) * (kIndexerThreshold - 1));
    std::memset(f.rows.data(), 0, sizeof(Row) * (kIndexerThreshold - 1));
    Ids span;
    for (int i = 0; i < 6; i++)
      span.push_back(uint32_t(2000 + i * 11));
    engine.options.prefill_tile = 1;
    engine.options.batched_gdp = false;
    for (auto id : span)
      engine.step(e, id, {});
    engine.options.prefill_tile = 6;
    engine.options.batched_gdp = true;
    engine.prefill(f, span, {});
    require(e.p->position == f.p->position,
            "indexer-crossing position differs");
    require(
        std::memcmp(e.p->frontier, f.p->frontier, sizeof(e.p->frontier)) == 0,
        "indexer-crossing frontier differs");
    require(std::memcmp(e.p->gdp, f.p->gdp, sizeof(e.p->gdp)) == 0,
            "indexer-crossing GDP state differs");
    for (size_t r = kIndexerThreshold - 1;
         r < kIndexerThreshold - 1 + span.size(); r++)
      require(std::memcmp(e.rows[r].layers, f.rows[r].layers,
                          sizeof(e.rows[r].layers)) == 0,
              "indexer-crossing KV row differs");
    require(std::all_of(f.p->frontier, f.p->frontier + dim,
                        [](float v) { return std::isfinite(v); }),
            "indexer-crossing frontier is not finite");
    std::cout << "indexer-threshold tile parity passed (2,047 -> 2,053)\n";
  }
  std::cout << "prefill layer-major parity passed (" << ids.size()
            << " tokens, tile 8, batched GDP)\n";
}
}  // namespace
int main(int argc, char** argv) {
  // All 256 possible packed byte pairs. Compare the GPU dot with explicit E2M1
  // values.
  constexpr float table[] = {0, .5,  1,  1.5,  2,  3,  4,  6,
                             0, -.5, -1, -1.5, -2, -3, -4, -6};
  std::vector<uint8_t> data(256 * 16), scale(256, 128);
  Vec input(32);
  input[0] = 1;
  input[1] = 2;
  for (int i = 0; i < 256; i++)
    data[i * 16] = i;
  batch_matches_scalar();
  batch_rejects();
  gdp_shape_parity();
  mixed_domain_parity();
  tiled_parity();
  Device gpu(DeviceConfig{1u << 20, 512u << 20, 4u << 20});
  auto y = gpu.expert(data.data(), scale.data(), 256, input);
  for (int i = 0; i < 256; ++i)
    require(y[i] == 2 * (table[i % 16] + 2 * table[i / 16]));
  Vec keys(2049);
  keys.back() = 1;
  auto ids = best(keys, 2048);
  require(ids.size() == 2048 && ids.front() == 2048 && ids.back() == 2046);
  require(fp8(500) == 448 && fp8(1.0625) == 1 && fp8(-1.1875) == -1.25);
  std::cout << "packed MXFP4 and ranking checks passed\n";
  if (argc == 1)
    return 0;
  // Real-weight GDP parity, opted in explicitly and with a bounded device so it
  // never reserves the production slab while another model is resident.
  if (argc >= 3 && std::string_view(argv[2]) == "--gdp") {
    gdp_batch_parity(argv[1]);
    std::cout << "GDP batch path passed\n";
    return 0;
  }
  if (argc >= 3 && std::string_view(argv[2]) == "--prefill") {
    prefill_tile_parity(argv[1]);
    std::cout << "prefill tile path passed\n";
    return 0;
  }
  Tokenizer tok(argv[1]);
  Engine engine(argv[1]);
  // Independently decode all nibbles in a real matrix and test group strides.
  auto& w = engine.weights.at("layers.5.experts.0.w1.weight");
  auto& scales = engine.weights.at("layers.5.experts.0.w1.weight_scale");
  Vec probe(768);
  for (int i = 0; i < 768; i++)
    probe[i] = (i % 7) - 3;
  auto pred = gpu.expert(w.ptr, scales.ptr, 4096, probe);
  for (size_t row = 0; row < 4096; row++) {
    double sum = 0;
    for (size_t k = 0; k < 768; k++) {
      auto index = row * 768 + k;
      auto raw = std::to_integer<unsigned>(w.ptr[index / 2]);
      auto exponent = std::to_integer<int>(scales.ptr[index / 32]) - 127;
      sum +=
          std::ldexp(double(table[(raw >> (4 * (index % 2))) & 15]), exponent) *
          probe[k];
    }
    require(std::abs(pred[row] - sum) < 1e-5 * (1 + std::abs(sum)));
  }
  std::cout << "audited " << engine.weights.tensors.size()
            << " tensors; real expert matched CPU\n"
            << std::flush;
  State state(8192);
  // Real indexer and attention weights, controlled synthetic history. All
  // historical index scores tie at zero. Positive output weight on the last
  // key can only evict the last historical row. Ensure no future row leaks.
  Vec x(dim);
  for (size_t i = 0; i < dim; ++i)
    x[i] = float(int(i % 13) - 6) / 7;
  state.p->position = 2048;
  auto before = engine.sparse(state, 0, "layers.5.attention.", x);
  auto& future = state.rows[2049].layers[0];
  std::fill_n(future.scale, 5, 1.f);
  for (auto& values : future.data)
    std::fill_n(values, 128, 0x78);
  auto after = engine.sparse(state, 0, "layers.5.attention.", x);
  require(before == after && before.size() == dim);
  require(std::all_of(before.begin(), before.end(),
                      [](float v) { return std::isfinite(v); }));
  // The first tied key is always selected. A change to its V must be visible.
  auto& visible = state.rows[0].layers[0];
  visible.scale[2] = 1.f;
  std::fill_n(visible.data[2], 128, 0x78);
  require(before != engine.sparse(state, 0, "layers.5.attention.", x));
  state.p->position = 0;
  std::cout << "sparse 2049-row future mask passed\n";
  if (argc == 5 && std::string_view(argv[2]) == "--trace") {
    std::ifstream history(argv[3]);
    Ids tokens;
    uint32_t id;
    while (history >> id) {
      require(id < vocab);
      tokens.push_back(id);
    }
    require(history.eof() && tokens.size() >= 2 && tokens.size() <= 8193);
    std::ofstream output(argv[4], std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    for (size_t i = 0; i + 1 < tokens.size(); i++) {
      engine.step(state, tokens[i], {});
      auto row = engine.logits(state);
      require(row.size() == vocab);
      output.write(reinterpret_cast<const char*>(row.data()),
                   row.size() * sizeof(float));
    }
    output.close();
    return 0;
  }
  Ids prompt = tok.prompt(
      gufo::ext::ChatRequest{{{gufo::ext::ChatRole::kUser, "What is 2+2?"}}});
  if (argc > 2) {
    prompt.clear();
    for (int i = 2; i < argc; i++)
      prompt.push_back(std::stoul(argv[i]));
  }
  for (auto id : prompt)
    engine.step(state, id, {});
  for (int i = 0; i < (argc > 2 ? 1 : 24); ++i) {
    auto logits = engine.logits(state);
    require(std::all_of(logits.begin(), logits.end(),
                        [](float x) { return std::isfinite(x); }));
    auto k = best(logits, 5);
    if (argc > 2) {
      std::ofstream f("logits.f32", std::ios::binary);
      f.write((char*)logits.data(), logits.size() * 4);
      for (auto id : k)
        std::cout << id << ":" << logits[id] << " ";
      break;
    }
    std::cout << tok.piece(k.front()) << std::flush;
    if (k.front() == 2)
      break;
    engine.step(state, k.front(), {});
  }
  std::cout << "\n";
}
