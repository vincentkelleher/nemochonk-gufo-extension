// Decode-bandwidth harness: measures the engine's steady-state decode rate
// and the useful DRAM-read bandwidth it implies.
//
// Usage: nemochonk_bwbench MODEL_DIR [prefill_tokens_file] [decode_steps]
//
// Useful bytes per token are the pinned-checkpoint accounting from
// tools/bytes_per_token.py (8.8332 GiB = 9,484,586,352 B: every dense
// projection, norm and wide-residual logit of the 40 blocks, the 10 routed
// experts of each of the 28 MoE blocks, the indexer of each of the 8 sparse
// blocks, the output head, one embedding row and the qscale companions).
// The criterion floor is 128 GB/s (50% of the 256 GB/s LPDDR5X-8000
// theoretical); the measured DRAM-read ceiling on this box is 239.76 GB/s.
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>

#include "engine.hpp"
using namespace nano;
namespace gch = std::chrono;
constexpr double kUsefulBytesPerToken = 9484586352.0;
constexpr double kTheoreticalGBs = 256.0;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: bwbench MODEL [prompt_ids_file] [steps]\n";
    return 2;
  }
  const size_t steps = argc > 3 ? std::stoul(argv[3]) : 32;
  Tokenizer tok(argv[1]);
  Engine engine(argv[1]);
  State state(8192);
  Ids prompt;
  if (argc > 2) {
    std::ifstream f(argv[2]);
    uint32_t id;
    while (f >> id)
      prompt.push_back(id);
  } else {
    prompt = tok.prompt(
        gufo::ext::ChatRequest{{{gufo::ext::ChatRole::kUser, "What is 2+2?"}}});
  }
  if (prompt.empty()) {
    std::cerr << "empty prompt\n";
    return 2;
  }
  // Warmup: first steps pay lazy dense uploads and page faults.
  for (auto id : prompt)
    engine.step(state, id, {});
  for (int i = 0; i < 2; i++) {
    auto logits = engine.logits(state);
    engine.step(state, best(logits, 1).front(), {});
  }
  size_t emitted = 0;
  const auto t0 = gch::steady_clock::now();
  for (size_t i = 0; i < steps; i++) {
    auto logits = engine.logits(state);
    auto id = best(logits, 1).front();
    engine.step(state, id, {});
    emitted++;
    if (id == 2)
      break;
  }
  const auto t1 = gch::steady_clock::now();
  const double s = gch::duration<double>(t1 - t0).count();
  const double tps = emitted / s;
  const double gbs = tps * kUsefulBytesPerToken / 1e9;
  std::cout << "decode steps: " << emitted << " in " << s << " s\n"
            << "tok/s: " << tps << "\n"
            << "useful GB/s: " << gbs << "\n"
            << "fraction of theoretical " << kTheoreticalGBs
            << " GB/s: " << (gbs / kTheoreticalGBs * 100) << "%\n"
            << (gbs >= 128.0 ? "CRITERION MET (>=50% theoretical)\n"
                             : "criterion NOT met (<128 GB/s)\n");
  // Output-head streaming microbenchmark: the head is the single largest
  // useful read (262144 x 3072 BF16 = 1.61 GB per call). Its rate bounds
  // what any fused pipeline can reach for the dense part of the token.
  if (argc > 4 && std::string_view(argv[4]) == "--head") {
    const int reps = 20;
    const auto h0 = gch::steady_clock::now();
    for (int i = 0; i < reps; i++)
      engine.logits(state);
    const auto h1 = gch::steady_clock::now();
    const double hs = gch::duration<double>(h1 - h0).count();
    const double head_bytes = 262144.0 * 3072 * 2;
    std::cout << "head GEMV: " << reps / hs << " calls/s, "
              << head_bytes * reps / hs / 1e9 << " GB/s streaming\n";
  }
  return gbs >= 128.0 ? 0 : 1;
}
