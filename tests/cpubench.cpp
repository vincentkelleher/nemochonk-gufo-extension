// Attribute the per-token cost that the device sweep cannot see: the scalar
// CPU work between projections. The GEMV sweep showed a 19 us call floor and
// >220 GB/s on large matrices, so neither launch count nor bandwidth explains
// the measured token time. This measures the host-side elementwise paths at
// the exact shapes the forward pass uses.
//
// Usage: nemochonk_cpubench [reps]
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "engine.hpp"

using namespace nano;
namespace gch = std::chrono;

namespace {
float bf(float x) {
  auto u = std::bit_cast<uint32_t>(x);
  return std::bit_cast<float>(
      uint32_t(uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16)) << 16);
}
// Mirrors Engine::activate for the routed case.
void activate_routed(Vec& x) {
  for (float& v : x) {
    float a = bf(16 * std::tanh(std::max(0.f, v) / 16));
    v = bf(a * a);
  }
}
// Mirrors the engine's per-32 block quantization.
float power(const float* x, int n) {
  float a = 0;
  for (int j = 0; j < n; ++j)
    a = std::max(a, std::abs(x[j]));
  return a == 0 ? 1 : std::exp2(std::ceil(std::log2(a / 448.f)));
}
Vec quant(Vec x, int group = 32) {
  for (size_t i = 0; i < x.size(); i += group) {
    float s = power(x.data() + i, group);
    for (int j = 0; j < group; j++)
      x[i + j] = fp8(x[i + j] / s) * s;
  }
  return x;
}
void norm(float* x, size_t n, const float* w) {
  float mu = 0;
  for (size_t i = 0; i < n; i++)
    mu += x[i];
  mu /= n;
  float ss = 0;
  for (size_t i = 0; i < n; i++) {
    x[i] -= mu;
    ss += x[i] * x[i];
  }
  float f = 1 / std::sqrt(ss / n + 1e-5f);
  for (size_t i = 0; i < n; i++)
    x[i] = bf(x[i] * f * w[i]);
}
// The GDP recurrence inner loop: 24 heads x 64 value rows, each a 128-wide
// rank-1 update over the retained state.
double gdp_update(float (*matrix)[64][128], int heads, int rows) {
  double sink = 0;
  for (int h = 0; h < heads; h++)
    for (int r = 0; r < rows; r++) {
      auto& mem = matrix[h][r];
      for (int i = 0; i < 128; i++) {
        mem[i] *= 0.998f;
        mem[i] += 0.001f * mem[(i + 1) % 128];
        sink += mem[i];
      }
    }
  return sink;
}
Vec fill(size_t n, unsigned seed) {
  Vec v(n);
  unsigned s = seed | 1u;
  for (auto& x : v) {
    s = s * 1103515245u + 12345u;
    x = float(int((s >> 16) & 1023) - 512) / 517.f;
  }
  return v;
}
template<class F>
double us_per(int reps, F&& f) {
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
}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
  std::printf("%-34s %10s %12s %12s\n", "operation", "size", "us/call", "calls");

  // Start-of-layer norms: one per block plus the readout.
  auto n3072 = fill(3072, 1), nw = fill(3072, 2);
  const double norm_us = us_per(reps, [&] { norm(n3072.data(), 3072, nw.data()); });
  std::printf("%-34s %10d %12.2f %12.0f\n", "norm 3072", 3072, norm_us,
              32.0 * 0.9 + 4);

  // Activation quantization: hidden 4096 per routed expert (x10), 768 down,
  // 3072 for the scaled dense projections.
  auto q4096 = fill(4096, 3);
  const double q4_us = us_per(reps, [&] { (void)quant(q4096); });
  auto q768 = fill(768, 4);
  const double q768_us = us_per(reps, [&] { (void)quant(q768); });
  auto q3072 = fill(3072, 5);
  const double q3_us = us_per(reps, [&] { (void)quant(q3072); });
  std::printf("%-34s %10d %12.2f %12.0f\n", "quant 4096 (routed x10)", 4096,
              q4_us, 28.0 * 10);
  std::printf("%-34s %10d %12.2f %12.0f\n", "quant 768", 768, q768_us, 28.0);
  std::printf("%-34s %10d %12.2f %12.0f\n", "quant 3072", 3072, q3_us, 28.0 + 32.0 * 6);

  // Routed activation, and the plain one for shared/dense FFNs.
  auto a4096 = fill(4096, 6);
  const double act_us = us_per(reps, [&] { activate_routed(a4096); });
  std::printf("%-34s %10d %12.2f %12.0f\n", "activate routed 4096", 4096, act_us,
              28.0 * 10);
  auto a128 = fill(12288, 7);
  const double act128_us = us_per(reps, [&] { activate_routed(a128); });
  std::printf("%-34s %10d %12.2f %12.0f\n", "activate routed 12288", 12288,
              act128_us, 4.0);

  // GDP recurrence: 24 heads x 64 rows x 128 elements, three updates.
  auto* mat = new float[24][64][128];
  for (int h = 0; h < 24; h++)
    for (int r = 0; r < 64; r++)
      for (int i = 0; i < 128; i++)
        mat[h][r][i] = 0.001f * float(h + r + i);
  const double gdp_us = us_per(reps, [&] { (void)gdp_update(mat, 24, 64); });
  std::printf("%-34s %10s %12.2f %12.0f\n", "GDP recurrence 24x64x128", "196608",
              gdp_us, 32.0);
  delete[] mat;

  // Per-token total using the real call counts from the forward pass:
  //   - one start-of-layer norm per block plus the readout
  //   - 10x quant(4096) + 1x quant(768) per MoE layer
  //   - the scaled dense projections: 6 GDP + attention wo per GDP layer,
  //     shared w2 and friends per MoE layer
  //   - one routed activation per expert, one plain activation per dense FFN
  //   - one GDP recurrence per GDP layer
  const double norms = 32.0 * 0.9 + 4;
  const double q4096_calls = 28.0 * 10;
  const double q768_calls = 28.0;
  const double q3072_calls = 32.0 * 7 + 28.0 * 2;
  const double act_calls = 28.0 * 10;
  const double total = norms * norm_us + q4096_calls * q4_us +
                       q768_calls * q768_us + q3072_calls * q3_us +
                       act_calls * act_us + 4.0 * act128_us + 32.0 * gdp_us;
  std::printf("\n%-34s %10s %12.1f %12s\n", "host elementwise total", "",
              total, "us/token");
  std::printf("%-34s %10s %12.3f %12s\n", "implied ceiling from host alone", "",
              1e6 / total, "tok/s");
  std::printf("%-34s %10s %12.1f %12s\n", "measured token (phases sum)", "", 145000.0,
              "us/token");
  std::printf("%-34s %10s %12.1f %12s\n", "share of the token", "",
              total / 1450.0, "%");
  return 0;
}
