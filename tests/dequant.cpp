// The long-context gather dequantizes one code per element and is the hottest
// inner loop at depth: 1.23 GB/s against a device that does 231.
//
// `value(uint8_t)` is a pure function of one byte with 256 possible inputs:
//   e = (c >> 3) & 15
//   return (c & 128 ? -1 : 1) * ldexp((c & 7) + (e ? 8 : 0), max(1, e) - 10)
// so a 256-entry table computed from that exact expression is bit-identical by
// construction for every possible input, not merely for the values seen so far.
//
// RED first: the table must be proven equivalent over all 256 codes, and the
// table path must beat the arithmetic path by a real margin. Until then the
// gather is the bottleneck.
//
// Usage: nemochonk_dequant
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace gch = std::chrono;
volatile double sink = 0;

namespace {
// The current path, verbatim from engine.cpp.
float value_arith(uint8_t c) {
  int e = (c >> 3) & 15;
  return (c & 128 ? -1 : 1) *
         std::ldexp(float((c & 7) + (e ? 8 : 0)), std::max(1, e) - 10);
}
struct Table {
  float v[256];
  Table() {
    for (int c = 0; c < 256; c++)
      v[c] = value_arith(uint8_t(c));
  }
};
const Table kTable;
inline float value_table(uint8_t c) {
  return kTable.v[c];
}
}  // namespace

int main() {
  // 1. Equivalence over the entire input space.
  int mismatches = 0;
  for (int c = 0; c < 256; c++) {
    const float a = value_arith(uint8_t(c));
    const float b = value_table(uint8_t(c));
    if (std::memcmp(&a, &b, sizeof(float)) != 0) {
      if (mismatches < 4)
        std::printf("  code %3d: arith %.9g table %.9g\n", c, a, b);
      mismatches++;
    }
  }
  std::printf("equivalence: %d of 256 codes differ\n", mismatches);
  if (mismatches != 0) {
    std::printf("FAIL: table is not bit-identical to the arithmetic path\n");
    return 1;
  }

  // 2. Throughput on the real gather shape: 2048 selected rows x 256 elements,
  //    K and V both, exactly what Engine::sparse does per layer.
  constexpr size_t sel = 2048, width = 256;
  std::vector<uint8_t> codes(sel * width);
  unsigned rng = 12345;
  for (auto& c : codes) {
    rng = rng * 1103515245u + 12345u;
    c = uint8_t(rng >> 24);
  }
  std::vector<float> scale(sel * 2, 1.0f);
  std::vector<float> out(2 * sel * width);

  auto run_arith = [&] {
    for (size_t i = 0; i < sel; i++)
      for (size_t j = 0; j < width; j++)
        out[2 * i * width + j] = scale[i] * value_arith(codes[i * width + j]);
    sink += out[0];
  };
  auto run_table = [&] {
    for (size_t i = 0; i < sel; i++)
      for (size_t j = 0; j < width; j++)
        out[2 * i * width + j] = scale[i] * value_table(codes[i * width + j]);
    sink += out[0];
  };
  // 3. Results must match too, on the real data path.
  std::vector<float> a(out), b(out);
  run_arith();
  a = out;
  run_table();
  b = out;
  if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
    std::printf("FAIL: gather output differs between paths\n");
    return 2;
  }
  std::printf("gather output identical (%zu floats)\n", a.size());

  const int reps = 20;
  double ta = 1e9, tb = 1e9;
  for (int i = 0; i < reps; i++) {
    auto t0 = gch::steady_clock::now();
    run_arith();
    ta = std::min(
        ta, gch::duration<double, std::milli>(gch::steady_clock::now() - t0)
                .count());
    t0 = gch::steady_clock::now();
    run_table();
    tb = std::min(
        tb, gch::duration<double, std::milli>(gch::steady_clock::now() - t0)
                .count());
  }
  const double bytes = double(sel) * width * sizeof(float);
  std::printf("arithmetic %7.3f ms  %6.2f GB/s\n", ta, bytes / ta / 1e6);
  std::printf("table      %7.3f ms  %6.2f GB/s\n", tb, bytes / tb / 1e6);
  std::printf("speedup    %7.2fx\n", ta / tb);

  // Gate: equivalence above is absolute; require the table to be materially
  // faster, otherwise the change is not worth carrying.
  constexpr double kMinSpeedup = 1.5;
  if (!(ta / tb >= kMinSpeedup)) {
    std::printf("FAIL: %.2fx is below the %.1fx requirement\n", ta / tb,
                kMinSpeedup);
    return 3;
  }
  std::printf("PASS: bit-identical over all 256 codes and %.2fx faster\n",
              ta / tb);
  return 0;
}
