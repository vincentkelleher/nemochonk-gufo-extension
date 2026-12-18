// The quantized-row attention kernel must match the host gather+attention path.
//
// The host path build k/v float buffers by dequantizing each selected row, then
// scores/softmaxes/accumulates. The kernel ships the codes and expands them on
// the device. Both must land on the same attention output, otherwise the
// traffic saving is not free.
//
// Also measures the traffic and time difference, since that is the whole point.
//
// Usage: nemochonk_quantattn
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "device.hpp"

using namespace nano;

namespace {
// The cache's row layout, duplicated here so the test does not reach into the
// extension's private header.
struct Row {
  uint8_t data[5][128];
  float scale[5];
};
static_assert(sizeof(Row) == 128 * 5 + 4 * 5);

float value_of(uint8_t c) {
  int e = (c >> 3) & 15;
  return (c & 128 ? -1 : 1) *
         std::ldexp(float((c & 7) + (e ? 8 : 0)), std::max(1, e) - 10);
}
float dot(const float* a, const float* b, size_t n) {
  float s = 0;
  for (size_t i = 0; i < n; i++)
    s += a[i] * b[i];
  return s;
}
// Host reference: gather then attention, exactly as Engine::sparse does it.
void host_path(const Vec& q, const std::vector<Row>& rows,
               const std::vector<int>& ids, Vec& out) {
  const size_t n = ids.size();
  Vec keys(n * 256), values(n * 256);
  for (size_t i = 0; i < n; i++) {
    const Row& r = rows[ids[i]];
    for (int j = 0; j < 256; j++) {
      keys[256 * i + j] = r.scale[j / 128] * value_of(r.data[j / 128][j % 128]);
      values[256 * i + j] =
          r.scale[2 + j / 128] * value_of(r.data[2 + j / 128][j % 128]);
    }
  }
  out.assign(4096, 0.f);
  Vec scores(n);
  for (int h = 0; h < 16; h++) {
    for (size_t i = 0; i < n; i++)
      scores[i] = dot(q.data() + 256 * h, keys.data() + 256 * i, 256) / 16;
    float m = *std::max_element(scores.begin(), scores.end()), s = 0;
    for (float& a : scores)
      a = std::exp(a - m), s += a;
    for (size_t i = 0; i < n; i++)
      for (int j = 0; j < 256; j++)
        out[h * 256 + j] += scores[i] * values[i * 256 + j];
    for (int j = 0; j < 256; j++)
      out[h * 256 + j] /= s;
  }
}
}  // namespace

int main() {
  Device gpu(1ULL << 20);
  // A history large enough that the ids actually select a subset, which is the
  // case that matters at depth.
  const size_t history = 8192;
  std::vector<Row> rows(history);
  unsigned rng = 31337;
  for (auto& r : rows) {
    for (auto& part : r.data)
      for (auto& c : part) {
        rng = rng * 1103515245u + 12345u;
        c = uint8_t((rng >> 24) & 0x7f);  // positive E4M3 codes
      }
    for (auto& s : r.scale) {
      rng = rng * 1103515245u + 12345u;
      s = 0.25f + float(rng >> 24) / 512.f;
    }
  }
  Vec q(16 * 256);
  for (auto& v : q) {
    rng = rng * 1103515245u + 12345u;
    v = float(int(rng >> 16) - 32768) / 32768.f;
  }
  // Ascending, evenly spread selection: the engine keeps ids sorted by score,
  // but order is irrelevant to correctness here and this makes the gather
  // pattern explicit.
  std::vector<int> ids;
  for (int i = 0; i < 2048; i++)
    ids.push_back(int(i * 4));

  Vec want;
  host_path(q, rows, ids, want);
  Vec got = gpu.attention_quantized(q, rows.data(), history, ids.data(),
                                    ids.size(), 0);
  if (got.size() != want.size()) {
    std::printf("FAIL: kernel returned %zu of %zu values\n", got.size(),
                want.size());
    return 1;
  }
  double worst = 0;
  for (size_t i = 0; i < want.size(); i++) {
    if (!std::isfinite(got[i])) {
      std::printf("FAIL: non-finite at %zu\n", i);
      return 1;
    }
    worst = std::max(worst, std::abs(double(got[i]) - double(want[i])) /
                                std::max(1e-6, std::abs(double(want[i]))));
  }
  // Device expf differs from libm exp, so this is a tolerance, not identity.
  constexpr double kTol = 2e-3;
  std::printf("parity: worst relative %.3e  %s\n", worst,
              worst <= kTol ? "ok" : "FAIL");
  if (worst > kTol)
    return 1;

  // Traffic and time: the reason to do this at all.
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
  Vec sink;
  const double host = bench([&] { host_path(q, rows, ids, sink); });
  const double dev = bench([&] {
    (void)gpu.attention_quantized(q, rows.data(), history, ids.data(),
                                  ids.size(), 0);
  });
  const double float_bytes = 2 * 2048 * 256 * sizeof(float);
  const double code_bytes = 2048 * sizeof(Row);
  std::printf("\n%-14s %8s %12s\n", "path", "ms", "MiB shipped");
  std::printf("%-14s %8.3f %12.2f\n", "host gather", host,
              float_bytes / (1 << 20));
  std::printf("%-14s %8.3f %12.2f   %5.2fx faster\n", "device quant", dev,
              code_bytes / (1 << 20), host / dev);

  // Shapes the kernel must reject.
  try {
    (void)gpu.attention_quantized(q, rows.data(), history, ids.data(), 3000, 0);
    std::printf("FAIL: n > 2048 accepted\n");
    return 1;
  } catch (const std::invalid_argument&) {
    std::printf("rejects n > 2048: ok\n");
  }
  std::printf("PASS: quantized attention matches the host path\n");
  return 0;
}
