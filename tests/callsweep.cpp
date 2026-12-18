// Separate fixed per-call cost from streaming bandwidth on the real device.
// Timing a shape sweep with the same kernel isolates where the 973 projections
// per token actually lose their time: a constant floor means launch/sync
// overhead, a rising GB/s slope means the memory path.
//
// Usage: nemochonk_callsweep [reps]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "device.hpp"

using namespace nano;
namespace gch = std::chrono;

namespace {
// BF16-exact payload so the kernel sees real operand classes.
std::vector<uint16_t> bf16_words(size_t n, unsigned seed) {
  std::vector<uint16_t> w(n);
  unsigned s = seed | 1u;
  for (auto& v : w) {
    s = s * 1103515245u + 12345u;
    // Keep the exponent small: a normal, in-range BF16 value.
    v = uint16_t(0x3f00 + ((s >> 16) & 0x00ff));
  }
  return w;
}
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
  const size_t reps = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 200;
  // 64 MiB slab: far more than any shape here needs, and no full model.
  Device gpu(64ULL << 20);
  std::printf("%10s %8s %10s %10s %10s %10s\n", "rows", "cols", "MiB",
              "us/call", "GB/s", "ns/row");
  const size_t cols = 3072;
  for (size_t rows : {24, 72, 512, 768, 3072, 4096, 12288}) {
    auto w = bf16_words(rows * cols, unsigned(rows));
    Vec x(cols);
    for (size_t i = 0; i < cols; i++)
      x[i] = float(int(i % 17) - 8) / 7.f;
    // Warm: first call pays the upload of this weight matrix.
    auto warm = gpu.dense(w.data(), nullptr, rows, x);
    if (warm.size() != rows)
      return 1;
    std::vector<double> samples;
    samples.reserve(reps);
    for (size_t r = 0; r < reps; r++) {
      const auto t0 = gch::steady_clock::now();
      auto y = gpu.dense(w.data(), nullptr, rows, x);
      const auto t1 = gch::steady_clock::now();
      if (y.size() != rows || !std::isfinite(y[0]))
        return 2;
      samples.push_back(gch::duration<double, std::micro>(t1 - t0).count());
    }
    const double us = median(samples);
    const double mib = double(rows) * cols * 2 / (1 << 20);
    std::printf("%10zu %8zu %10.2f %10.2f %10.1f %10.1f\n", rows, cols, mib, us,
                mib / 1024.0 / (us / 1e6), us * 1000.0 / double(rows));
  }
  // Least squares on us = a + b*rows over the sweep above would give the fixed
  // cost directly; print the smallest-shape floor for the same purpose.
  return 0;
}
