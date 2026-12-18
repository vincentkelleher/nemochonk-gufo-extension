// The GPU attention kernel must reproduce the host path before it can replace
// it. This compares Device::attention against an inline copy of the host loop
// over the same inputs, across the shapes the engine actually uses.
//
// Usage: nemochonk_attnparity
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "device.hpp"

using namespace nano;

namespace {
// The host path, copied from Engine::sparse's attention loop.
void host_attention(const Vec& q, const Vec& keys, const Vec& values, size_t n,
                    Vec& out) {
  out.assign(4096, 0.f);
  Vec scores(n);
  for (int h = 0; h < 16; h++) {
    for (size_t i = 0; i < n; i++) {
      float d = 0;
      for (int j = 0; j < 256; j++)
        d += q[256 * h + j] * keys[256 * i + j];
      scores[i] = d / 16;
    }
    float m = *std::max_element(scores.begin(), scores.end()), s = 0;
    for (float& a : scores) {
      a = std::exp(a - m);
      s += a;
    }
    for (size_t i = 0; i < n; i++)
      for (int j = 0; j < 256; j++)
        out[h * 256 + j] += scores[i] * values[i * 256 + j];
    for (int j = 0; j < 256; j++)
      out[h * 256 + j] = out[h * 256 + j] / s;
  }
}
}  // namespace

int main() {
  Device gpu(1ULL << 20);
  Vec q(16 * 256);
  unsigned rng = 4242;
  auto next = [&] {
    rng = rng * 1103515245u + 12345u;
    return float(int(rng >> 16) - 32768) / 32768.f;
  };
  for (auto& v : q)
    v = next();

  int failures = 0;
  for (size_t n : {1u, 2u, 37u, 256u, 257u, 1024u, 2047u, 2048u}) {
    Vec keys(n * 256), values(n * 256);
    for (auto& v : keys)
      v = next();
    for (auto& v : values)
      v = next();
    Vec want;
    host_attention(q, keys, values, n, want);
    Vec got = gpu.attention(q, keys, values, n);
    if (got.size() != want.size()) {
      std::printf("n=%4zu: kernel returned %zu values (allocation failed?)\n",
                  n, got.size());
      failures++;
      continue;
    }
    double worst = 0;
    size_t finite = 0;
    for (size_t i = 0; i < want.size(); i++) {
      if (!std::isfinite(got[i]))
        continue;
      finite++;
      const double denom = std::max(1e-6, std::abs(double(want[i])));
      worst =
          std::max(worst, std::abs(double(got[i]) - double(want[i])) / denom);
    }
    if (finite != want.size()) {
      std::printf("n=%4zu: %zu non-finite outputs\n", n, want.size() - finite);
      failures++;
      continue;
    }
    // The kernel's softmax keeps exp values and divides once at the end, and
    // reassociates the max/sum reductions across threads, so this is a
    // tolerance bound rather than bit-identity.
    constexpr double kTol = 2e-3;  // device expf vs libm exp
    const bool ok = worst <= kTol;
    std::printf("n=%4zu: worst relative %.3e  %s\n", n, worst,
                ok ? "ok" : "FAIL");
    if (!ok)
      failures++;
  }
  // Shape validation must reject nonsense rather than read out of bounds.
  try {
    (void)gpu.attention(q, Vec(256), Vec(256), 2049);
    std::printf("FAIL: n > 2048 was accepted\n");
    failures++;
  } catch (const std::invalid_argument&) {
    std::printf("rejects n > 2048: ok\n");
  }
  if (failures) {
    std::printf("FAIL: %d case(s)\n", failures);
    return 1;
  }
  std::printf("PASS: GPU attention matches the host path across all shapes\n");

  // Speed at the shape that matters: 2048 selected keys, 16 heads.
  {
    const size_t n = 2048;
    Vec keys(n * 256), values(n * 256);
    for (auto& v : keys)
      v = next();
    for (auto& v : values)
      v = next();
    Vec want;
    auto bench = [&](auto&& f) {
      double best = 1e9;
      for (int i = 0; i < 5; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        best = std::min(best, std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count());
      }
      return best;
    };
    const double host =
        bench([&] { host_attention(q, keys, values, n, want); });
    const double dev = bench([&] { (void)gpu.attention(q, keys, values, n); });
    constexpr double kFlops = 2.0 * 16 * 2048 * 256 * 2;
    std::printf("\n%-10s %8s %12s\n", "path", "ms", "GFLOP/s");
    std::printf("%-10s %8.3f %12.2f\n", "host", host, kFlops / host / 1e6);
    std::printf("%-10s %8.3f %12.2f   %5.2fx\n", "device", dev,
                kFlops / dev / 1e6, host / dev);
  }
  return 0;
}
