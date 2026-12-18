// Where does prefill time actually go, per prompt token?
//
// The runner currently executes a prompt as one `Engine::step` per token, so a
// prefill token costs the same as a decode token - including the 34 launches,
// the 1 MiB logits download and the full MoE routing. A batched tile should
// amortise all three across the tokens in the tile.
//
// This measures the real thing: feed N prompt tokens through `step` and report
// per-token cost, so the prefill baseline is a number rather than an
// assumption.
//
// Usage: nemochonk_prefill MODEL [tokens]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "engine.hpp"
using namespace nano;
namespace gch = std::chrono;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: nemochonk_prefill MODEL [tokens]\n");
    return 2;
  }
  const size_t tokens = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 128;

  const auto t_load0 = gch::steady_clock::now();
  Engine e(argv[1]);
  e.preload_experts();
  e.grouped_experts = true;
  e.gpu_attention = true;
  const auto t_load1 = gch::steady_clock::now();
  std::printf("load+preload %.2f s, slab %.3f GiB\n",
              gch::duration<double>(t_load1 - t_load0).count(),
              double(e.gpu.expert_cached_bytes()) / double(1ULL << 30));

  State st(tokens + 8);
  const std::vector<uint32_t> seed{1, 36, 3745, 69242, 1322, 7435, 1719, 1449};

  // One warm token so allocator, caches and clocks are settled.
  e.step(st, seed[0], {});

  const auto t0 = gch::steady_clock::now();
  for (size_t i = 0; i < tokens; i++)
    e.step(st, seed[i % seed.size()], {});
  const auto t1 = gch::steady_clock::now();
  const double s = gch::duration<double>(t1 - t0).count();

  std::printf("prefill %zu tokens in %.3f s\n", tokens, s);
  std::printf("  %.2f tok/s   %.2f ms/token\n", double(tokens) / s,
              s * 1000.0 / double(tokens));
  // Compare with the decode rate at depth: if a prefill token costs a decode
  // token there is no batching at all, which is the current state.
  std::printf("  (decode reference: ~103 ms/token at depth 2100)\n");
  return 0;
}
