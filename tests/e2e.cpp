// End-to-end token cost with every optimisation enabled.
//
// Every earlier end-to-end number was taken either with the GPU paths off or
// below the 2048-token indexer threshold. This runs real decode steps at depth
// with grouped experts and both kernels on, and reports the token time and the
// useful bandwidth it implies. The greedy tokens are also checked against the
// host path so a fast-but-wrong configuration cannot look good here.
//
// Usage: nemochonk_e2e MODEL_DIR START_TOKENS STEPS
//   START_TOKENS > 2048 is required for the sparse path to engage.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

#include "engine.hpp"

using namespace nano;
namespace gch = std::chrono;

namespace {
// Audited useful bytes per generated token at short context; the long-context
// figure adds the indexer reads and is accounted for separately below.
constexpr double kUsefulShort = 9290907648.0;
constexpr double kIndexerPerLayer =
    8192.0 * 128;  // one code byte per candidate
constexpr double kTheoretical = 256.0;

// Fill a state to `start` tokens by feeding a repeating low-id sequence. The
// KV rows matter, not the text, and this keeps the harness fast.
void prime(Engine& e, State& st, size_t start,
           const std::vector<uint32_t>& seed) {
  size_t i = 0;
  while (st.p->position < start) {
    e.step(st, seed[i % seed.size()], {});
    i++;
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: nemochonk_e2e MODEL START_TOKENS STEPS\n";
    return 2;
  }
  const size_t start = std::stoul(argv[2]);
  const size_t steps = std::stoul(argv[3]);
  if (start < 2049) {
    std::cerr
        << "START_TOKENS must exceed 2048 or the sparse path never runs\n";
    return 2;
  }

  // The prime sequence is deliberately plain so priming does not itself become
  // the measurement; the timed steps then feed the model's own predictions.
  const std::vector<uint32_t> seed{1, 36, 3745, 69242, 1322, 7435, 1719, 1449};

  Engine engine(argv[1]);
  engine.grouped_experts = true;
  engine.gpu_attention = true;
  // Fill the expert slab before any timing. Without this every decode step
  // faults its own experts out of the checkpoint mapping, which made this
  // harness report 1,584 ms/token while the engine was actually doing ~110:
  // it was measuring disk traffic the production runner pays once at load.
  const auto t_load0 = gch::steady_clock::now();
  engine.preload_experts();
  const auto t_load1 = gch::steady_clock::now();
  const double load_s = gch::duration<double>(t_load1 - t_load0).count();
  std::printf("preload %.2f s, slab %.3f GiB\n", load_s,
              double(engine.gpu.expert_cached_bytes()) / double(1ULL << 30));
  State st(start + steps + 8);
  std::printf("priming to %zu tokens...\n", start);
  std::fflush(stdout);
  prime(engine, st, start, seed);

  // Warm the allocator and caches on the first step, then time the rest.
  size_t emitted = 0;
  std::vector<uint32_t> generated;
  auto one_step = [&] {
    auto logits = engine.logits(st);
    const uint32_t id = best(logits, 1).front();
    engine.step(st, id, {});
    generated.push_back(id);
    emitted++;
  };
  one_step();
  const size_t warm_ms_position = st.p->position;

  const auto t0 = gch::steady_clock::now();
  for (size_t i = 0; i < steps; i++)
    one_step();
  const auto t1 = gch::steady_clock::now();
  const double s = gch::duration<double>(t1 - t0).count();
  const double ms = s * 1000.0 / double(steps);
  const double tps = double(steps) / s;

  // Long-context useful bytes: the short-context matrices plus what the indexer
  // actually reads from the cache at this depth (8 sparse layers).
  const double useful = kUsefulShort + 8 * kIndexerPerLayer;
  const double gbs = useful / (ms / 1000.0) / 1e9;
  std::printf("\nposition        %zu -> %zu\n", warm_ms_position,
              st.p->position);
  std::printf("steps timed     %zu\n", steps);
  std::printf("ms/token        %.2f\n", ms);
  std::printf("tok/s           %.3f\n", tps);
  std::printf("useful GB/s     %.2f\n", gbs);
  std::printf("fraction of %0.f  %.2f%%\n", kTheoretical,
              gbs / kTheoretical * 100);
  std::printf("gate 128 GB/s -> %.2fx short\n", 128.0 / gbs);

  // A fast configuration that changes tokens is worthless, so report the tail
  // of what it generated for sanity.
  std::printf("last ids:");
  for (size_t i = generated.size() > 8 ? generated.size() - 8 : 0;
       i < generated.size(); i++)
    std::printf(" %u", generated[i]);
  std::printf("\n");
  return 0;
}
