// Time one real Engine::step at depth, split only by "before/after", to see
// what the engine actually charges per token versus the harness component sums.
#include <chrono>
#include <cstdio>
#include <vector>

#include "engine.hpp"
using namespace nano;
namespace gch = std::chrono;
int main(int argc, char** argv) {
  Engine e(argv[1]);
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
  const int reps = 8;
  double t_step = 0, t_logits = 0;
  for (int r = 0; r < reps; r++) {
    auto a = gch::steady_clock::now();
    auto l = e.logits(st);
    auto b = gch::steady_clock::now();
    e.step(st, best(l, 1).front(), {});
    auto c = gch::steady_clock::now();
    t_logits += gch::duration<double, std::milli>(b - a).count();
    t_step += gch::duration<double, std::milli>(c - b).count();
  }
  std::printf(
      "logits %.1f ms   step %.1f ms   total %.1f ms  (= %.0f ms/token)\n",
      t_logits / reps, t_step / reps, (t_logits + t_step) / reps,
      (t_logits + t_step) / reps);
  std::printf("in-step stages, last step:\n");
  std::printf("  gdp %7.1f  sparse %7.1f  moe %7.1f  read %7.1f  write %7.1f\n",
              e.last_gdp_ms, e.last_sparse_ms, e.last_moe_ms, e.last_read_ms,
              e.last_write_ms);
  const double accounted = e.last_gdp_ms + e.last_sparse_ms + e.last_moe_ms +
                           e.last_read_ms + e.last_write_ms;
  std::printf("  sum %7.1f ms  (step %.1f ms, unaccounted %.1f)\n", accounted,
              t_step / reps, t_step / reps - accounted);
  return 0;
}
