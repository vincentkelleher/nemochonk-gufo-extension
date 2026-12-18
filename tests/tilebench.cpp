// Synthetic tiled-projection throughput: how much a weight read amortizes over
// prefill lanes. No model weights are mapped, so this runs while another model
// is resident and costs only a bounded amount of device memory.
//
// Usage: nemochonk_tilebench [widths...]
// Default widths are 1,2,4,8,16,32.
//
// Throughput, not latency, is the metric: `tokens/s` is the lane count divided
// by the per-call time, and `speedup` is that rate relative to width 1.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "device.hpp"

using namespace nano;
namespace gch = std::chrono;

namespace {
// Deterministic BF16 payload as the device consumes it: raw uint16 words. A
// float buffer would upload different bytes and measure a different kernel.
std::vector<uint16_t> bf16_words(size_t n, unsigned seed) {
  std::vector<uint16_t> out(n);
  unsigned s = seed | 1u;
  for (auto& x : out) {
    s = s * 1103515245u + 12345u;
    // A finite BF16 value: mantissa/exponent kept well clear of NaN/Inf.
    float v = float(int((s >> 16) & 2047) - 1024) / 1024.f;
    auto u = std::bit_cast<uint32_t>(v);
    x = uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16);
  }
  return out;
}
std::vector<float> activations(size_t lanes, size_t cols) {
  std::vector<float> xs(lanes * cols);
  for (size_t l = 0; l < lanes; l++) {
    std::vector<uint16_t> one = bf16_words(cols, 100 + unsigned(l));
    for (size_t i = 0; i < cols; i++)
      xs[l * cols + i] = std::bit_cast<float>(uint32_t(one[i]) << 16);
  }
  return xs;
}
}  // namespace

int main(int argc, char** argv) {
  std::vector<size_t> widths;
  for (int i = 1; i < argc; i++) {
    size_t w = std::strtoul(argv[i], nullptr, 10);
    if (w == 0) {
      std::fprintf(stderr, "widths must be positive\n");
      return 2;
    }
    if (std::find(widths.begin(), widths.end(), w) == widths.end())
      widths.push_back(w);
  }
  if (widths.empty())
    widths = {1, 2, 4, 8, 16, 32};
  // The activation buffer covers the widest requested tile, whatever order the
  // widths were given in: sizing it from the last argument would overrun.
  const size_t max_width = *std::max_element(widths.begin(), widths.end());
  // A 3072 -> 3072 projection is the GDP query shape: one full weight stream
  // per call if unbatched.
  const size_t rows = 3072, cols = 3072, reps = 64;
  auto w = bf16_words(rows * cols, 7);
  auto xs = activations(max_width, cols);
  // Cap scratch at 256 MiB: bounded regardless of host memory, and large enough
  // for a 32-lane 3072-wide tile.
  Device gpu(DeviceConfig{1u << 20, 256u << 20, 256u << 20});
  const double weight_bytes = double(rows) * cols * 2;
  std::printf("projection %zux%zu BF16 (%.2f MiB per weight read), %zu reps\n",
              rows, cols, weight_bytes / (1 << 20), reps);
  std::printf("%6s %12s %12s %12s %12s\n", "width", "ms/call", "tokens/s",
              "GB/s/read", "speedup");
  // The speedup column is a throughput ratio against the narrowest measured
  // width, so `tilebench 32 4` still reports a meaningful number instead of the
  // 1.00x a missing width-1 baseline would leave behind.
  double base_rate = 0;
  std::vector<size_t> order = widths;
  std::sort(order.begin(), order.end());
  for (size_t width : order) {
    GemvJob job{w.data(), nullptr, xs.data(), rows, cols, false, 0, width};
    auto warm = gpu.gemv({job});
    if (warm.size() != 1 || warm[0].size() != rows * width) {
      std::fprintf(stderr, "unexpected tile output size at width %zu\n", width);
      return 1;
    }
    // Consistency: every lane must be finite, no partial output.
    for (float v : warm[0])
      if (!std::isfinite(v)) {
        std::fprintf(stderr, "nonfinite tile output at width %zu\n", width);
        return 1;
      }
    const auto t0 = gch::steady_clock::now();
    for (size_t r = 0; r < reps; r++)
      (void)gpu.gemv({job});
    const auto t1 = gch::steady_clock::now();
    const double ms = gch::duration<double, std::milli>(t1 - t0).count() / reps;
    const double rate = double(width) * 1000.0 / ms;
    if (!base_rate)
      base_rate = rate;
    const double gbs = weight_bytes / (ms / 1000.0) / 1e9;
    std::printf("%6zu %12.3f %12.2f %12.2f %12.2fx\n", width, ms, rate, gbs,
                base_rate > 0 ? rate / base_rate : 1.0);
  }
  return 0;
}
