#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "engine.hpp"

using namespace nano;
namespace {
float bf16(float x) {
  auto word = std::bit_cast<uint32_t>(x);
  word += 32767 + ((word >> 16) & 1);
  return std::bit_cast<float>(word & 0xffff0000u);
}
Vec reference(Device& gpu, const ExpertPairs& weights, const Vec& x) {
  Vec output;
  for (const auto& pair : weights) {
    auto hidden = gpu.expert(pair.w1, pair.s1, 4096, x);
    for (auto& f : hidden) {
      float a = bf16(16 * std::tanh(std::max(0.f, bf16(f)) / 16));
      f = bf16(a * a);
    }
    for (size_t i = 0; i < hidden.size(); i += 32) {
      auto* begin = &hidden[i];
      float m = *std::max_element(begin, begin + 32);
      float s = m ? std::exp2(std::ceil(std::log2(m / 448.f))) : 1;
      for (int j = 0; j < 32; ++j)
        begin[j] = fp8(begin[j] / s) * s;
    }
    auto out = gpu.expert(pair.w2, pair.s2, 768, hidden);
    output.insert(output.end(), out.begin(), out.end());
  }
  return output;
}
void compare(const Vec& want, const Vec& got) {
  if (want.size() != got.size() || want.size() != 10 * 768)
    throw std::runtime_error("unexpected routed shape");
  for (size_t i = 0; i < want.size(); ++i)
    if (!std::isfinite(got[i]) || std::memcmp(&want[i], &got[i], sizeof(float)))
      throw std::runtime_error("routed output mismatch at " +
                               std::to_string(i));
}
}  // namespace
int main(int argc, char** argv) {
  if (argc == 3) {
    // Same device and weights; keep scalar and candidate histories separate.
    Engine engine(argv[1]);
    std::ifstream input(argv[2]);
    Ids prompt;
    uint32_t id;
    while (input >> id)
      prompt.push_back(id);
    if (!input.eof() || prompt.empty() || prompt.size() > 1024)
      throw std::invalid_argument("expected a short token file");
    State a(1152), b(1152);
    for (auto t : prompt) {
      engine.grouped_experts = false;
      engine.step(a, t, {});
      engine.grouped_experts = true;
      engine.step(b, t, {});
      if (std::memcmp(a.p.get(), b.p.get(), sizeof(Private)) ||
          std::memcmp(&a.rows[a.p->position - 1], &b.rows[b.p->position - 1],
                      sizeof(Row)))
        throw std::runtime_error("routed state mismatch");
    }
    if (engine.logits(a) != engine.logits(b))
      throw std::runtime_error("routed logits mismatch");
    std::cout << "full prompt state and logits match, tokens=" << prompt.size()
              << std::endl;
    // Prime the same greedy history once so only the kernel path varies.
    Ids control;
    for (int pass = 0; pass < 5; ++pass) {
      State state(1152);
      *state.p = *a.p;
      state.rows = a.rows;
      engine.grouped_experts = pass == 2 || pass == 3;
      Ids output;
      output.reserve(64);
      auto cached = engine.gpu.expert_cached_bytes();
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < 64; ++i) {
        auto token = best(engine.logits(state), 1).front();
        engine.step(state, token, {});
        output.push_back(token);
        if (token == 2)
          break;
      }
      double elapsed = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - start)
                           .count();
      if (!pass)
        control = output;
      if (output != control)
        throw std::runtime_error("greedy token mismatch");
      if (pass && engine.gpu.expert_cached_bytes() != cached)
        throw std::runtime_error("expert residency changed during timing");
      // Full-model step including logits, not just expert traffic. Short
      // context only: GDP + sparse + dense FFN + shared/router/latent +
      // packed experts with scales + output. Exclude load-time qscale bytes.
      constexpr double matrix_gb = (3944742912ULL + 434110464 + 603979776 +
                                    1761607680 + 935854080 + 1610612736) /
                                   1e9;
      double tps = output.size() / elapsed;
      std::cout << (pass == 0                ? "warmup"
                    : engine.grouped_experts ? "grouped"
                                             : "scalar")
                << " tokens=" << output.size() << " seconds=" << elapsed
                << " tok/s=" << tps
                << " short-context matrix GB/s=" << tps * matrix_gb
                << std::endl;
    }
    return 0;
  }
  constexpr size_t n = 4096 * 768 / 2;
  std::vector<uint8_t> data(20 * n), scales(data.size() / 16);
  unsigned rng = 43;
  for (auto& byte : data) {
    rng = 1664525u * rng + 1013904223u;
    byte = rng >> 24;
  }
  for (size_t i = 0; i < scales.size(); ++i)
    scales[i] = 116 + (i % 7);
  ExpertPairs weights{};
  for (size_t i = 0; i < weights.size(); ++i) {
    size_t off = 2 * i * n;
    weights[i] = {data.data() + off, scales.data() + off / 16,
                  data.data() + off + n, scales.data() + (off + n) / 16};
  }
  Vec x(768);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = float(int(i % 23) - 11) / 8;
  Device gpu(40ULL << 20);
  const auto want = reference(gpu, weights, x);
  if (gpu.expert_cached_bytes() != data.size() + scales.size())
    throw std::runtime_error("resident test requires 32 MiB of expert storage");
  compare(want, gpu.routed(weights, x));
  std::reverse(weights.begin(), weights.end());
  compare(reference(gpu, weights, x), gpu.routed(weights, x));
  Vec zero(768);
  compare(reference(gpu, weights, zero), gpu.routed(weights, zero));
  Device spill(2u << 20);
  compare(reference(gpu, weights, x), spill.routed(weights, x));
  try {
    (void)gpu.routed(weights, Vec(767));
    throw std::runtime_error("invalid activation width accepted");
  } catch (const std::invalid_argument&) {
  }
  std::cout
      << "routed ten-expert bit parity passed: order, zero, spill, shape\n";
  if (argc > 1) {
    for (bool grouped : {false, true, true, false}) {
      const auto t = std::chrono::steady_clock::now();
      for (int i = 0; i < 50; ++i)
        (void)(grouped ? gpu.routed(weights, x) : reference(gpu, weights, x));
      auto ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t)
                    .count();
      std::cout << (grouped ? "grouped" : "scalar") << " ms/set: " << ms / 50
                << '\n';
    }
  }
  // Is the ~70 GB/s above real, or is a 30 MiB working set simply fitting in
  // this device's 32 MB Infinity Cache? The engine reaches only 35.3 GB/s on
  // the same kernel and shapes (0.89 ms/layer with 28,672 matrices spread over
  // a 47 GiB slab), and the whole question of whether the MoE stage has 21
  // ms/token of recoverable headroom turns on which number is physical.
  //
  // This cycles a 1.2 GiB pool so nothing can be cached, and compares against
  // the single hot set. If cold matches hot, the in-engine deficit is a real
  // defect worth attacking. If cold collapses toward 35 GB/s, then scattered
  // 3 MiB reads are simply slower than a contiguous stream and the in-engine
  // figure is the achievable one.
  if (argc > 1 && std::string(argv[1]) == "cache") {
    constexpr int sets = 40;  // 40 x 30 MiB = 1.2 GiB, 37x the L3
    std::vector<uint8_t> big(20 * n * sets), bs(big.size() / 16);
    unsigned rng2 = 97;
    for (auto& byte : big) {
      rng2 = 1664525u * rng2 + 1013904223u;
      byte = rng2 >> 24;
    }
    for (size_t i = 0; i < bs.size(); ++i)
      bs[i] = 116 + (i % 7);
    std::vector<ExpertPairs> pool(sets);
    for (int s = 0; s < sets; ++s)
      for (size_t i = 0; i < 10; ++i) {
        size_t off = size_t(s) * 20 * n + 2 * i * n;
        pool[s][i] = {big.data() + off, bs.data() + off / 16,
                      big.data() + off + n, bs.data() + (off + n) / 16};
      }
    // Slab must hold the whole pool: stage_expert places each matrix
    // permanently and never recycles.
    Device cold(1300ULL << 20);
    const double gb = 30.0 * 1024 * 1024 / 1e9;
    auto timed = [&](const char* label, auto&& fn) {
      fn();  // warm
      std::vector<double> v;
      for (int rep = 0; rep < 5; ++rep) {
        const auto t = std::chrono::steady_clock::now();
        fn();
        v.push_back(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t)
                        .count() /
                    sets);
      }
      std::sort(v.begin(), v.end());
      std::printf("%-22s %8.3f ms/set  %6.1f GB/s\n", label, v[v.size() / 2],
                  gb / (v[v.size() / 2] / 1000) / 1e9 * 1e9);
    };
    timed("hot (same set)", [&] {
      for (int s = 0; s < sets; ++s)
        (void)cold.routed(pool[0], x);
    });
    timed("cold (1.2 GiB pool)", [&] {
      for (int s = 0; s < sets; ++s)
        (void)cold.routed(pool[s], x);
    });
    // The engine's real shape: 28 MoE layers x 10 experts, all resident, read
    // once per token. That is 840 MiB touched per token from a slab far larger
    // than L3, and it is the figure to reproduce - 52.5 GB/s above is
    // still 1.5x better than the 35.3 the engine measures, so something about
    // the engine's access pattern (not the kernel) accounts for the difference.
    constexpr int layers = 28;  // 28 x 30 MiB = 840 MiB
    std::vector<uint8_t> sl(20 * n * layers), ss(sl.size() / 16);
    for (auto& b2 : sl) {
      rng2 = 1664525u * rng2 + 1013904223u;
      b2 = rng2 >> 24;
    }
    for (size_t i = 0; i < ss.size(); ++i)
      ss[i] = 116 + (i % 7);
    std::vector<ExpertPairs> lay(layers);
    for (int s = 0; s < layers; ++s)
      for (size_t i = 0; i < 10; ++i) {
        size_t off = size_t(s) * 20 * n + 2 * i * n;
        lay[s][i] = {sl.data() + off, ss.data() + off / 16, sl.data() + off + n,
                     ss.data() + (off + n) / 16};
      }
    Device tslab(900ULL << 20);
    const double gbt = 840.0 * 1024 * 1024 / 1e9;
    std::vector<double> v;
    auto once = [&] {
      for (int s = 0; s < layers; ++s)
        (void)tslab.routed(lay[s], x);
    };
    once();
    for (int rep = 0; rep < 5; ++rep) {
      const auto t = std::chrono::steady_clock::now();
      once();
      v.push_back(std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t)
                      .count());
    }
    std::sort(v.begin(), v.end());
    std::printf("%-22s %8.3f ms/token %6.1f GB/s\n", "28 layers (engine shape)",
                v[v.size() / 2], gbt / (v[v.size() / 2] / 1000) / 1e9 * 1e9);
    std::printf("pool resident %.1f MiB, slab %.1f MiB\n",
                double(tslab.expert_cached_bytes()) / (1 << 20), 900.0);
  }
}
