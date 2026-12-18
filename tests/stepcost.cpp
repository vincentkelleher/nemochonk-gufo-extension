// Time one real Engine::step at depth, split only by "before/after", to see
// what the engine actually charges per token versus the harness component sums.
//
// Stage timers are accumulated over every timed step. An earlier version
// printed the *last* step's stage sum next to the *average* step time, which
// manufactured a 40-100 ms "unaccounted" residual out of ordinary step-to-step
// variance. Both sides must now be averages over the same window.
#include <chrono>
#include <cstdio>
#include <gufo/ext/host_budget.hpp>
#include <vector>

#include "engine.hpp"
using namespace nano;
namespace gch = std::chrono;
int main(int argc, char** argv) {
  // Recorded before the engine exists so a small slab can be traced to the
  // budget the sizer actually saw rather than guessed at afterwards.
  std::printf(
      "before Engine: %s\n",
      gufo::ext::DescribeHostMemory(gufo::ext::SampleHostMemory()).c_str());
  std::printf("host available before Engine: %.3f GiB\n",
              double(gufo::ext::HostAvailableBytes()) / double(1ULL << 30));
  Engine e(argv[1]);
  std::printf(
      "after  Engine: %s\n",
      gufo::ext::DescribeHostMemory(gufo::ext::SampleHostMemory()).c_str());
  std::printf("host available after  Engine: %.3f GiB\n",
              double(gufo::ext::HostAvailableBytes()) / double(1ULL << 30));
  // Mirror production: `Runner` fills the slab at load.
  e.preload_experts();
  std::printf("slab after preload: %.3f GiB cached\n",
              double(e.gpu.expert_cached_bytes()) / double(1ULL << 30));
  e.grouped_experts = true;
  e.profile = true;
  e.gpu_attention = true;
  State st(2200);
  const std::vector<uint32_t> seed{1, 36, 3745, 69242, 1322, 7435, 1719, 1449};
  size_t i = 0;
  while (st.p->position < 2100) {
    e.step(st, seed[i % seed.size()], {});
    i++;
  }
  // warm
  {
    auto l = e.logits(st);
    e.step(st, best(l, 1).front(), {});
  }
  e.gpu.reset_counters();
  const int reps = 8;
  double t_step = 0, t_logits = 0;
  double s_gdp = 0, s_sparse = 0, s_moe = 0, s_read = 0, s_write = 0;
  for (int r = 0; r < reps; r++) {
    auto a = gch::steady_clock::now();
    auto l = e.logits(st);
    auto b = gch::steady_clock::now();
    e.step(st, best(l, 1).front(), {});
    auto c = gch::steady_clock::now();
    t_logits += gch::duration<double, std::milli>(b - a).count();
    t_step += gch::duration<double, std::milli>(c - b).count();
    s_gdp += e.last_gdp_ms;
    s_sparse += e.last_sparse_ms;
    s_moe += e.last_moe_ms;
    s_read += e.last_read_ms;
    s_write += e.last_write_ms;
  }
  const double step = t_step / reps, logits = t_logits / reps;
  std::printf(
      "logits %.1f ms   step %.1f ms   total %.1f ms  (= %.0f ms/token)\n",
      logits, step, logits + step, logits + step);
  std::printf("in-step stages, mean of %d steps:\n", reps);
  std::printf("  gdp %7.1f  sparse %7.1f  moe %7.1f  read %7.1f  write %7.1f\n",
              s_gdp / reps, s_sparse / reps, s_moe / reps, s_read / reps,
              s_write / reps);
  const double accounted = (s_gdp + s_sparse + s_moe + s_read + s_write) / reps;
  std::printf("  sum %7.1f ms  (step %.1f ms, unaccounted %.1f)\n", accounted,
              step, step - accounted);
  const auto& k = e.gpu.counters();
  std::printf(
      "counters: launches %zu  h2d %zu calls %.1f MiB  d2h %zu calls %.1f "
      "MiB  evictions %zu\n",
      k.launches, k.h2d_calls, double(k.h2d_bytes) / (1 << 20), k.d2h_calls,
      double(k.d2h_bytes) / (1 << 20), k.expert_evictions);
  std::printf("slab: capacity %.3f GiB  cached %.3f GiB\n",
              double(e.gpu.expert_slab_capacity()) / double(1ULL << 30),
              double(e.gpu.expert_cached_bytes()) / double(1ULL << 30));
  return 0;
}
