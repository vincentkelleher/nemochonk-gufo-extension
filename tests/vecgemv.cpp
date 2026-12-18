// Is the staged-fetch GEMV bit-identical to the strided one?
//
// `mv_stage` was written specifically to keep the reduction order: it stages
// weights through shared memory with 128-bit loads, then thread `t` sums
// elements t, t+128, ... exactly as before. So the gate is bit-identity, not a
// tolerance. If this reports any differing byte, the staging changed arithmetic
// and the kernel must not ship.
//
// Usage: nemochonk_vecgemv MODEL
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "device.hpp"
#include "nano.hpp"

using namespace nano;
namespace gch = std::chrono;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: nemochonk_vecgemv MODEL\n");
    return 2;
  }
  Weights w(argv[1]);
  Device dev;

  const char* names[] = {"wq", "wk", "wv", "wo", "wo_gate"};
  int failures = 0;
  for (const char* name : names) {
    const std::string base = std::string("layers.0.attention.") + name;
    const auto& t = w.at(base + ".weight");
    Vec x(t.cols);
    for (size_t i = 0; i < t.cols; i++)
      x[i] = float(int(i * 7 % 29) - 14) / 8.f;

    // Warm both paths so the weight upload is not timed.
    dev.set_vector_gemv(false);
    Vec want = dev.dense(t.ptr, nullptr, int(t.rows), x);
    auto a = gch::steady_clock::now();
    for (int rep = 0; rep < 5; rep++)
      want = dev.dense(t.ptr, nullptr, int(t.rows), x);
    auto b = gch::steady_clock::now();

    dev.set_vector_gemv(true);
    Vec got = dev.dense(t.ptr, nullptr, int(t.rows), x);
    auto c = gch::steady_clock::now();
    for (int rep = 0; rep < 5; rep++)
      got = dev.dense(t.ptr, nullptr, int(t.rows), x);
    auto d = gch::steady_clock::now();
    dev.set_vector_gemv(false);

    const bool identical =
        want.size() == got.size() &&
        std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0;
    size_t differ = 0;
    double worst = 0;
    for (size_t i = 0; i < std::min(want.size(), got.size()); i++) {
      if (want[i] != got[i])
        differ++;
      worst = std::max(worst, std::fabs(double(want[i]) - double(got[i])) /
                                  std::max(1e-9, std::fabs(double(want[i]))));
    }
    const double stride_ms =
        gch::duration<double, std::milli>(b - a).count() / 5;
    const double stage_ms =
        gch::duration<double, std::milli>(d - c).count() / 5;
    std::printf(
        "%-8s rows %6zu  strided %7.3f ms  staged %7.3f ms  %5.2fx  "
        "%s",
        name, t.rows, stride_ms, stage_ms, stride_ms / stage_ms,
        identical ? "BIT-IDENTICAL" : "differs");
    if (!identical)
      std::printf("  (%zu values, worst rel %.2e)", differ, worst);
    std::printf("\n");
    if (!identical)
      failures++;
  }
  if (failures) {
    std::printf("FAIL: %d shape(s) not bit-identical\n", failures);
    return 1;
  }
  std::printf("staged fetch is bit-identical on every shape\n");
  return 0;
}
