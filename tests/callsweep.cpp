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
  // Cold sweep: the loop above reuses one matrix per shape, and at 3072 wide
  // the 24 MiB for 4096 rows fits this device's 32 MB Infinity Cache, so those
  // GB/s are L3 figures. Cycling `sets` distinct matrices of the same shape
  // forces DRAM and gives the rate a real token sees.
  //
  // This matters: the MoE stage moves 1.31 GiB through `shared_experts.w1/w2`
  // and the question of whether ~11 ms/token is recoverable there depends
  // entirely on which of the two numbers is physical.
  std::printf("\n%-10s %8s %10s %10s %10s\n", "cold sets", "rows", "MiB/set",
              "us/set", "GB/s");
  for (size_t cols : {3072, 4096}) {
    for (size_t rows : {768, 3072}) {
      constexpr size_t sets = 48;  // 48 x 24 MiB = 1.1 GiB for 4096 rows
      std::vector<std::vector<uint16_t>> pool;
      pool.reserve(sets);
      for (size_t s = 0; s < sets; s++)
        pool.push_back(bf16_words(rows * cols, unsigned(rows + s * 7919)));
      Vec x(cols);
      for (size_t i = 0; i < cols; i++)
        x[i] = float(int(i % 17) - 8) / 7.f;
      // Upload every matrix once so the timed loop is DRAM reads, not H2D.
      // Both geometries are measured: `Device` alone is the strided `mv4`
      // path, but the engine ships the staged fetch (`Engine`'s constructor
      // enables it), so the staged number is the one that describes
      // production. 4096 cols covers shared_experts.w2 and sparse wo, which
      // previously fell back to strided because kStageMaxCols was 3072.
      for (bool staged : {false, true}) {
        Device cold(2048ULL << 20);
        cold.set_vector_gemv(staged);
        for (auto& w : pool)
          (void)cold.dense(w.data(), nullptr, rows, x);
        std::vector<double> samples;
        for (size_t r = 0; r < 8; r++) {
          const auto t0 = gch::steady_clock::now();
          for (auto& w : pool)
            (void)cold.dense(w.data(), nullptr, rows, x);
          const auto t1 = gch::steady_clock::now();
          samples.push_back(gch::duration<double, std::micro>(t1 - t0).count() /
                            sets);
        }
        const double us = median(samples);
        const double mib = double(rows) * cols * 2 / (1 << 20);
        char label[32];
        std::snprintf(label, sizeof label, "%s %zu",
                      staged ? "staged" : "strided", sets);
        std::printf("%-10s %8zu %10.2f %10.2f %10.1f\n", label, rows, mib, us,
                    mib / 1024.0 / (us / 1e6));
      }
    }
  }
  return 0;
}
