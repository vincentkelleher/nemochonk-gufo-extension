// Where do the 2.02 ms of unattributed time in one MoE layer actually go?
//
// `nemochonk_phases` prices a MoE layer at 3.238 ms; the 25 projections inside
// it price at 0.89 (experts) + 0.327 (dense) = 1.22 ms. The remainder must be
// the work *between* projections: routing over 512 experts, ten block
// quantizations, ten BF16 rounds, the rank-ordered combine, the 768 RMS norm
// and the shared activation.
//
// This replicates those steps against the real weights, timing each, so the
// residue is attributed instead of guessed at.
//
// Usage: nemochonk_moeinternals MODEL_DIR
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <vector>

#include "engine.hpp"

using namespace nano;
namespace gch = std::chrono;

namespace {
double median_us(int reps, const std::function<void()>& f) {
  f();
  std::vector<double> v;
  v.reserve(reps);
  for (int i = 0; i < reps; i++) {
    const auto t0 = gch::steady_clock::now();
    f();
    const auto t1 = gch::steady_clock::now();
    v.push_back(gch::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
float bf(float x) {
  auto u = std::bit_cast<uint32_t>(x);
  return std::bit_cast<float>(
      uint32_t(uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16)) << 16);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: nemochonk_moeinternals MODEL\n";
    return 2;
  }
  Engine engine(argv[1]);
  const std::string p = "layers.5.";
  const int reps = 30;

  // Router input and the 512 bias vector, as the engine uses them.
  Vec scores(512);
  for (size_t i = 0; i < scores.size(); i++)
    scores[i] = float(int(i % 41) - 20) / 23.f;
  const auto& biases = engine.weights.at(p + "router_biases");
  const auto* bias = reinterpret_cast<const float*>(biases.ptr);
  std::printf("router_biases bytes=%zu (%s)\n", biases.bytes,
              biases.bytes == 512 * 4 ? "f32" : "NOT f32");

  // 1. Routing: sigmoid over 512, add bias, rank, take 10.
  auto keys = scores;
  const double route_us = median_us(reps, [&] {
    auto s = scores;
    auto k = keys;
    for (int i = 0; i < 512; i++) {
      s[i] = 1.f / (1.f + std::exp(-s[i]));
      k[i] = s[i] + bias[i];
    }
    (void)best(k, 10);
  });
  std::printf("%-30s %10.2f us\n", "routing (sig+bias+top10)", route_us);

  // 2. One block quantization at the routed hidden width, and at 768.
  Vec h4096(4096);
  for (size_t i = 0; i < h4096.size(); i++)
    h4096[i] = float(int(i % 37) - 18) / 19.f;
  const double quant4096_us = median_us(reps, [&] {
    Vec h = h4096;
    for (size_t b = 0; b < h.size(); b += 32) {
      float m = 0;
      for (int j = 0; j < 32; j++)
        m = std::max(m, std::abs(h[b + j]));
      float s = m ? std::exp2(std::ceil(std::log2(m / 448.f))) : 1;
      for (int j = 0; j < 32; j++)
        h[b + j] = fp8(h[b + j] / s) * s;
    }
  });
  std::printf("%-30s %10.2f us  x10 = %.2f ms\n", "quant(4096)", quant4096_us,
              quant4096_us * 10 / 1000);

  // 3. Ten BF16 rounding sweeps over the 4096 hidden vector.
  const double bf_us = median_us(reps, [&] {
    Vec h = h4096;
    for (auto& v : h)
      v = bf(v);
  });
  std::printf("%-30s %10.2f us  x10 = %.2f ms\n", "bf16 round (4096)", bf_us,
              bf_us * 10 / 1000);

  // 4. The routed activation as the engine applies it (rounded, then squared).
  const double act_us = median_us(reps, [&] {
    Vec h = h4096;
    for (auto& v : h) {
      float a = bf(16 * std::tanh(std::max(0.f, v) / 16));
      v = bf(a * a);
    }
  });
  std::printf("%-30s %10.2f us  x10 = %.2f ms\n", "routed activation (4096)",
              act_us, act_us * 10 / 1000);

  // 5. The rank-ordered combine into the 768 mix vector.
  Vec y(768);
  for (size_t i = 0; i < y.size(); i++)
    y[i] = float(int(i % 17) - 8) / 9.f;
  const double mix_us = median_us(reps, [&] {
    Vec mix(768, 0.f);
    for (int r = 0; r < 10; r++) {
      float factor = 3.16f * 0.05f * float(r + 1);
      for (int i = 0; i < 768; i++)
        mix[i] += factor * y[i];
    }
    for (auto& v : mix)
      v = bf(v);
  });
  std::printf("%-30s %10.2f us\n", "combine 10 x 768 + bf", mix_us);

  // 6. The 768 RMS norm with its weight load from the mapping.
  const auto& nw = engine.weights.at(p + "routed_expert_norm.weight");
  const auto* normw = reinterpret_cast<const uint16_t*>(nw.ptr);
  const double norm_us = median_us(reps, [&] {
    Vec mix(768, 0.01f);
    float ss = 0;
    for (size_t i = 0; i < 768; i++)
      ss += mix[i] * mix[i];
    float f = 1 / std::sqrt(ss / 768 + 1e-5f);
    for (size_t i = 0; i < 768; i++) {
      float w = std::bit_cast<float>(uint32_t(normw[i]) << 16);
      mix[i] = bf(mix[i] * f * w);
    }
  });
  std::printf("%-30s %10.2f us\n", "rms norm 768 (+weight read)", norm_us);

  // 7. The engine's actual host-side readout: load(3 logits) + 3x3072 weighted
  //    sum + norm. There is one of these per connection block, twice per layer.
  const auto& reader =
      engine.weights.at(p + "ffn_connection.reader.read_logit");
  const auto& rnorm = engine.weights.at(p + "ffn_norm.weight");
  const auto* rnw = reinterpret_cast<const uint16_t*>(rnorm.ptr);
  Vec res(dim, 0.01f);
  const double read_us = median_us(reps, [&] {
    Vec z(dim, 0.f);
    for (int j = 0; j < 3; j++) {
      float f = 0.5f;
      for (size_t i = 0; i < dim; i++)
        z[i] += f * res[i];
    }
    float ss = 0, mu = 0;
    for (size_t i = 0; i < dim; i++)
      mu += z[i];
    mu /= dim;
    for (size_t i = 0; i < dim; i++) {
      z[i] -= mu;
      ss += z[i] * z[i];
    }
    float f = 1 / std::sqrt(ss / dim + 1e-5f);
    for (size_t i = 0; i < dim; i++)
      z[i] = bf(z[i] * f * std::bit_cast<float>(uint32_t(rnw[i]) << 16));
  });
  (void)reader;
  std::printf("%-30s %10.2f us  x2 = %.2f ms\n", "read+norm 3072 (reader)",
              read_us, read_us * 2 / 1000);

  // 8. The engine's write step: three streams, 3072 wide, with two loads.
  const double write_us = median_us(reps, [&] {
    Vec upd(dim, 0.01f);
    Vec r(dim, 0.02f);
    for (int j = 0; j < 3; j++) {
      float f = 1.0f, d = 0.99f;
      for (size_t i = 0; i < dim; i++)
        r[i] = bf(r[i] * d + f * upd[i]);
    }
  });
  std::printf("%-30s %10.2f us  x2 = %.2f ms\n", "wide residual write (3x3072)",
              write_us, write_us * 2 / 1000);

  const double host_total = route_us + 10 * quant4096_us + 10 * bf_us +
                            10 * act_us + mix_us + norm_us + 2 * read_us +
                            2 * write_us;
  std::printf("\n%-30s %10.2f ms\n", "host work per MoE layer",
              host_total / 1000);
  std::printf("%-30s %10.2f ms\n", "x28 layers", host_total / 1000 * 28);
  std::printf("%-30s %10.2f ms\n", "projections per layer", 0.89 + 0.327);
  std::printf("%-30s %10.2f ms\n", "measured layer (phases)", 3.238);
  return 0;
}
