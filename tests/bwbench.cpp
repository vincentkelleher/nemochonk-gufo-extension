// Decode-bandwidth harness: measures the engine's steady-state decode rate
// and the useful DRAM-read bandwidth it implies.
//
// Usage:
//   nemochonk_bwbench MODEL_DIR [prompt_ids_file] [decode_steps] [--head]
//                     [--batched-gdp]
//   nemochonk_bwbench MODEL_DIR --prefill IDS_FILE TOKENS [TILE]
//   [--batched-gdp]
//
// `--batched-gdp` opts into the single-launch GDP projection pack on either
// mode, so the two can be compared on identical inputs.
//
// The `--prefill` mode times the production prompt path (Engine::prefill, the
// same seam the runner uses) over a stable token file with a fresh state,
// warmed weights and a synchronized final frontier. It counts only newly
// consumed tokens.
//
// Two byte numerators are reported:
//
//   conservative  The plan's audited count of matrices the AR forward path
//                 actually streams per generated token: 9,290,907,648 B below
//                 the indexer threshold and 9,316,270,080 B above it. Excludes
//                 dense load-time scales, tiny vectors, the embedding lookup,
//                 KV/state/activation traffic and non-AR heads. This is the
//                 numerator the decode gate is defined on.
//   legacy        9,484,586,352 B, the original harness figure from
//                 tools/bytes_per_token.py. It sums every `.qscale_weight`
//                 including non-AR branches, materializes scaling once rather
//                 than per token, and counts indexer work before position
//                 2,048. Kept only as a comparison.
//
// The criterion floor is 128 GB/s (50% of the 256 GB/s LPDDR5X-8000
// theoretical); the measured DRAM-read ceiling on this box is 239.76 GB/s.
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string_view>

#include "engine.hpp"
using namespace nano;
namespace gch = std::chrono;
constexpr double kLegacyBytesPerToken = 9484586352.0;
constexpr double kConservativeShort = 9290907648.0;
constexpr double kConservativeLong = 9316270080.0;
// Position at which the sparse layers start running the indexer query path.
constexpr size_t kIndexerStart = 2048;
constexpr double kTheoreticalGBs = 256.0;

namespace {
// Parse the shared flags out of an argument list, returning the rest in order.
struct Flags {
  bool head = false, batched_gdp = false;
  std::vector<std::string> rest;
};
Flags parse(int argc, char** argv, int first) {
  Flags f;
  for (int i = first; i < argc; i++) {
    std::string_view a = argv[i];
    if (a == "--head")
      f.head = true;
    else if (a == "--batched-gdp")
      f.batched_gdp = true;
    else
      f.rest.emplace_back(a);
  }
  return f;
}
// True when this command sequence ever reached the indexer threshold.
bool reaches_indexer(size_t start, size_t steps) {
  return start + steps > kIndexerStart;
}
// The conservative numerator for a run that starts at `start` and consumes
// `steps` generated tokens.
double conservative_bytes(size_t start, size_t steps) {
  double total = 0;
  for (size_t i = 0; i < steps; i++)
    total +=
        start + i >= kIndexerStart ? kConservativeLong : kConservativeShort;
  return total;
}
void report(const char* label, double gbs) {
  std::cout << label << " GB/s: " << gbs << "\n"
            << label << " fraction of theoretical " << kTheoreticalGBs
            << " GB/s: " << (gbs / kTheoreticalGBs * 100) << "%\n";
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: bwbench MODEL [prompt_ids_file] [steps] [--head] "
                 "[--batched-gdp]\n"
                 "       bwbench MODEL --prefill IDS_FILE TOKENS [TILE] "
                 "[--batched-gdp]\n";
    return 2;
  }
  Flags flags = parse(argc, argv, 2);
  Engine::Options options;
  options.batched_gdp = flags.batched_gdp;
  // Prefill mode: time the production tile path over a stable token file, with
  // a fresh state and only newly consumed tokens counted.
  if (flags.rest.size() >= 3 && flags.rest[0] == "--prefill") {
    const size_t tokens_wanted = std::stoul(flags.rest[2]);
    const size_t tile = flags.rest.size() > 3 ? std::stoul(flags.rest[3]) : 8;
    if (tile == 0) {
      std::cerr << "tile must be positive\n";
      return 2;
    }
    std::ifstream f(flags.rest[1]);
    Ids ids;
    uint32_t id;
    while (f >> id)
      ids.push_back(id);
    if (ids.size() < tokens_wanted) {
      std::cerr << "token file has " << ids.size() << " ids, need "
                << tokens_wanted << "\n";
      return 2;
    }
    ids.resize(tokens_wanted);
    options.prefill_tile = tile;
    Engine engine(argv[1], options);
    // Warm weights and kernels without consuming the timed prompt: run one
    // real token through the same seam, then discard that state.
    {
      State warm(8192);
      engine.prefill(warm, std::span<const uint32_t>(ids).first(1), {});
    }
    State timed(8192);
    const auto t0 = gch::steady_clock::now();
    engine.prefill(timed, ids, {});
    // Endpoint synchronization: force the frontier out so no work is deferred.
    auto frontier = Vec(timed.p->frontier, timed.p->frontier + dim);
    const auto t1 = gch::steady_clock::now();
    const double ms = gch::duration<double, std::milli>(t1 - t0).count();
    if (timed.p->position != tokens_wanted)
      std::cerr << "prefill stopped at " << timed.p->position << " of "
                << tokens_wanted << "\n";
    std::cout << "prefill tokens: " << timed.p->position << " tile " << tile
              << " batched-gdp " << (flags.batched_gdp ? "on" : "off") << "\n"
              << "prefill ms: " << ms << "\n"
              << "prefill tok/s: " << double(tokens_wanted) * 1000.0 / ms
              << "\n"
              << "ttft ms (prompt only): " << ms << "\n"
              << "frontier checksum: " << std::fixed
              << frontier[0] + frontier[dim - 1] << "\n";
    return timed.p->position == tokens_wanted ? 0 : 1;
  }
  const size_t steps = flags.rest.size() >= 2 ? std::stoul(flags.rest[1]) : 32;
  Tokenizer tok(argv[1]);
  Engine engine(argv[1], options);
  State state(8192);
  Ids prompt;
  if (!flags.rest.empty()) {
    std::ifstream f(flags.rest[0]);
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
  const size_t start = state.p->position;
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
  const double legacy = tps * kLegacyBytesPerToken / 1e9;
  const double conservative = conservative_bytes(start, emitted) / s / 1e9;
  std::cout << "decode steps: " << emitted << " in " << s << " s (start "
            << start << ", batched-gdp " << (flags.batched_gdp ? "on" : "off")
            << ")\n"
            << "tok/s: " << tps << "\n";
  report("conservative", conservative);
  report("legacy", legacy);
  if (emitted && !reaches_indexer(start, emitted))
    std::cout << "note: run stayed below the indexer threshold at "
              << kIndexerStart << "\n";
  std::cout << (conservative >= 128.0
                    ? "CRITERION MET on the conservative numerator (>=50% "
                      "theoretical)\n"
                    : "criterion NOT met on the conservative numerator (<128 "
                      "GB/s)\n");
  // Output-head streaming microbenchmark: the head is the single largest
  // useful read (262144 x 3072 BF16 = 1.61 GB per call). Its rate bounds
  // what any fused pipeline can reach for the dense part of the token.
  if (flags.head) {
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
  return conservative >= 128.0 ? 0 : 1;
}
