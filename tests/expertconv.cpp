// Does expert traffic converge to zero once the working set is resident?
// Earlier runs showed H2D bytes tracking slab growth exactly, which means the
// traffic is first-touch, not re-upload: the 44.6 GiB working set is simply
// larger than what 6 tokens can reach. This runs enough steps for the slab to
// saturate and reports traffic and throughput per step, so the cold ramp and
// the steady state are distinguishable.
//
// Usage: nemochonk_expertconv MODEL_DIR STEPS
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>

#include "engine.hpp"

using namespace nano;
namespace gch = std::chrono;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: nemochonk_expertconv MODEL [steps]\n";
    return 2;
  }
  const size_t steps = argc > 2 ? std::stoul(argv[2]) : 120;
  Engine engine(argv[1]);
  // Measure the best configuration available: grouped expert dispatch.
  engine.grouped_experts = true;
  State state(1024);
  Ids feed{1, 36, 3745, 69242, 1322, 7435};
  std::printf("slab capacity %.3f GiB, working set 47.414 GiB\n",
              double(engine.gpu.expert_slab_capacity()) / double(1ULL << 30));
  std::printf("%6s %12s %12s %10s %10s\n", "step", "H2D MiB", "slab GiB", "ms",
              "tok/s");
  double window_ms = 0;
  size_t window_n = 0;
  for (size_t i = 0; i < steps; i++) {
    engine.gpu.reset_counters();
    const auto t0 = gch::steady_clock::now();
    for (auto id : feed)
      engine.step(state, id, {});
    auto logits = engine.logits(state);
    const auto t1 = gch::steady_clock::now();
    const double ms = gch::duration<double, std::milli>(t1 - t0).count();
    window_ms += ms;
    window_n += feed.size();
    feed = {best(logits, 1).front()};
    const auto& c = engine.gpu.counters();
    // Report every 10 steps plus the final row to keep the log readable.
    if (i % 10 == 0 || i + 1 == steps) {
      std::printf("%6zu %12.1f %12.3f %10.2f %10.2f\n", i,
                  double(c.h2d_bytes) / (1 << 20),
                  double(engine.gpu.expert_cached_bytes()) / double(1ULL << 30),
                  window_ms / double(window_n),
                  1000.0 * double(window_n) / window_ms);
      std::fflush(stdout);
      window_ms = 0;
      window_n = 0;
    }
  }
  return 0;
}
