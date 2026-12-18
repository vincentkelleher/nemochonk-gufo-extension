// Median-of-N decode measurement.
//
// `nemochonk_stepcost` reports one 8-step window, and identical binaries here
// have measured 101.4 and 112.0 ms/token back to back (GDP alone swinging
// 35.5 -> 46.0). A single window cannot separate a 3 ms change from that noise,
// so this repeats the timed loop, keeps every sample, and reports the median
// plus the spread.
//
// Usage: nemochonk_median MODEL [samples] [steps]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "engine.hpp"
using namespace nano;
namespace gch = std::chrono;
int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: nemochonk_median MODEL [samples] [steps]\n");
    return 2;
  }
  const int samples = argc > 2 ? std::atoi(argv[2]) : 7;
  const int steps = argc > 3 ? std::atoi(argv[3]) : 8;
  if (samples < 1 || steps < 1) {
    std::fprintf(stderr, "samples and steps must be positive\n");
    return 2;
  }

  Engine e(argv[1]);
  // Under host contention the slab cannot hold all 28,672 matrices and
  // `preload_experts` throws. That is the documented contended-floor case, not
  // a failure: fall back to the bounded pool and say so, rather than refusing
  // to measure. ROOT-CAUSE records why the two cases differ so much.
  try {
    e.preload_experts();
  } catch (const std::exception& ex) {
    std::printf("preload skipped: %s\n", ex.what());
  }
  e.grouped_experts = true;
  e.profile = true;
  e.gpu_attention = true;
  std::printf("slab %.3f GiB cached\n",
              double(e.gpu.expert_cached_bytes()) / double(1ULL << 30));

  State st(2200);
  const std::vector<uint32_t> seed{1, 36, 3745, 69242, 1322, 7435, 1719, 1449};
  size_t i = 0;
  while (st.p->position < 2100) {
    e.step(st, seed[i % seed.size()], {});
    i++;
  }
  // Warm the allocator, the caches and the clock ramp.
  for (int w = 0; w < 3; w++) {
    auto l = e.logits(st);
    e.step(st, best(l, 1).front(), {});
  }

  std::vector<double> tok;
  std::vector<double> gdp, moe, sparse;
  for (int s = 0; s < samples; s++) {
    e.gpu.reset_counters();
    double t_logits = 0, t_step = 0;
    double s_gdp = 0, s_moe = 0, s_sparse = 0;
    for (int r = 0; r < steps; r++) {
      auto a = gch::steady_clock::now();
      auto l = e.logits(st);
      auto b = gch::steady_clock::now();
      e.step(st, best(l, 1).front(), {});
      auto c = gch::steady_clock::now();
      t_logits += gch::duration<double, std::milli>(b - a).count();
      t_step += gch::duration<double, std::milli>(c - b).count();
      s_gdp += e.last_gdp_ms;
      s_moe += e.last_moe_ms;
      s_sparse += e.last_sparse_ms;
    }
    tok.push_back((t_logits + t_step) / steps);
    gdp.push_back(s_gdp / steps);
    moe.push_back(s_moe / steps);
    sparse.push_back(s_sparse / steps);
  }
  const auto& k = e.gpu.counters();
  const double launches = double(k.launches) / (double(samples) * steps);

  auto stat = [](std::vector<double> v, const char* name) {
    std::sort(v.begin(), v.end());
    const double med = v[v.size() / 2];
    std::printf("  %-7s median %7.2f  min %7.2f  max %7.2f  spread %5.1f%%\n",
                name, med, v.front(), v.back(),
                (v.back() - v.front()) / med * 100.0);
    return med;
  };
  std::printf("samples %d x %d steps, position >= 2100\n", samples, steps);
  const double med = stat(tok, "token");
  stat(gdp, "gdp");
  stat(moe, "moe");
  stat(sparse, "sparse");
  // The MoE stage is 44.86 ms while the routed GEMV costs 16.8 ms at this exact
  // shape (tests/routed, `28 layers (engine shape)`), so the difference is
  // structure. This is where that gets attributed instead of assumed.
  std::printf(
      "  moe split: proj %5.2f  route %5.2f  quant %5.2f  experts %5.2f"
      "  tail %5.2f  shared %5.2f  (sum %5.2f)\n",
      e.moe_proj_ms, e.moe_route_ms, e.moe_quant_ms, e.moe_experts_ms,
      e.moe_tail_ms, e.moe_shared_ms,
      e.moe_proj_ms + e.moe_route_ms + e.moe_quant_ms + e.moe_experts_ms +
          e.moe_tail_ms + e.moe_shared_ms);
  std::printf("  launches/token %.1f   h2d %.1f MiB/token   evictions %zu\n",
              launches, double(k.h2d_bytes) / (1 << 20) / (samples * steps),
              k.expert_evictions);
  const double useful = 9316270080.0;  // audited bytes/token at this depth
  const double gbs = useful / (med / 1000.0) / 1e9;
  std::printf(
      "\nmedian %.2f ms/token = %.2f tok/s = %.2f GB/s = %.2f%% of 256\n", med,
      1000.0 / med, gbs, gbs / 256.0 * 100.0);
  return 0;
}
