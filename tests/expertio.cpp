// Is the routed-expert slab actually holding the working set, or spilling every
// token? The device streams large matrices at >220 GB/s and host elementwise
// work is only ~14% of the token, so the remaining time has to be transfer.
// Counts real H2D traffic and slab occupancy across consecutive decode steps.
//
// Usage: nemochonk_expertio MODEL_DIR [steps]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>

#include "engine.hpp"

using namespace nano;
namespace gch = std::chrono;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: nemochonk_expertio MODEL [steps]\n";
    return 2;
  }
  const size_t steps = argc > 2 ? std::stoul(argv[2]) : 4;
  Engine engine(argv[1]);
  State state(512);
  Ids prompt{1, 36, 3745, 69242, 1322, 7435};
  std::printf("slab capacity: %.3f GiB (expert working set is 44.625 GiB)\n",
              double(engine.gpu.expert_slab_capacity()) / double(1ULL << 30));
  std::printf("%6s %14s %14s %14s %10s %10s %10s\n", "step", "H2D calls",
              "H2D MiB", "slab GiB", "ms", "mallocs", "evictions");
  for (size_t i = 0; i < steps; i++) {
    engine.gpu.reset_counters();
    const auto t0 = gch::steady_clock::now();
    for (auto id : prompt)
      engine.step(state, id, {});
    auto logits = engine.logits(state);
    const auto t1 = gch::steady_clock::now();
    const auto& c = engine.gpu.counters();
    const double ms = gch::duration<double, std::milli>(t1 - t0).count();
    // Feed the model's own prediction back so the next step differs.
    prompt = {best(logits, 1).front()};
    std::printf("%6zu %14zu %14.1f %14.3f %10.2f %10zu %10zu\n", i, c.h2d_calls,
                double(c.h2d_bytes) / (1 << 20),
                double(engine.gpu.expert_cached_bytes()) / double(1ULL << 30),
                ms, c.expert_mallocs, c.expert_evictions);
    std::fflush(stdout);
  }
  return 0;
}
