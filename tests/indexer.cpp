// The indexer scoring kernel must reproduce the host scan exactly.
//
// Unlike attention, this has no transcendental and no cross-thread reduction:
// each candidate's score is one 128-element accumulation per head, in the same
// order the host uses. So the correct gate is BIT-IDENTITY, not a tolerance.
//
// Usage: nemochonk_indexer
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "device.hpp"

using namespace nano;

namespace {
struct Row {
  uint8_t data[5][128];
  float scale[5];
};
static_assert(sizeof(Row) == 128 * 5 + 4 * 5);

float decode(uint8_t c) {
  int e = (c >> 3) & 15;
  return (c & 128 ? -1 : 1) *
         std::ldexp(float((c & 7) + (e ? 8 : 0)), std::max(1, e) - 10);
}
// The host scan, copied from Engine::sparse's indexer loop.
void host_scores(const Vec& iq, const Vec& wt, const std::vector<Row>& rows,
                 Vec& out) {
  out.assign(rows.size(), 0.f);
  for (size_t i = 0; i < rows.size(); i++) {
    const Row& r = rows[i];
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int j = 0; j < 128; j++) {
      const float v = r.scale[4] * decode(r.data[4][j]);
      a0 += v * iq[j];
      a1 += v * iq[128 + j];
      a2 += v * iq[256 + j];
      a3 += v * iq[384 + j];
    }
    out[i] = wt[0] * std::max(0.f, a0) + wt[1] * std::max(0.f, a1) +
             wt[2] * std::max(0.f, a2) + wt[3] * std::max(0.f, a3);
  }
}
}  // namespace

int main() {
  Device gpu(1ULL << 20);
  for (size_t history : {1u, 2u, 255u, 256u, 257u, 2048u, 4096u, 8192u}) {
    std::vector<Row> rows(history);
    unsigned rng = 777u + unsigned(history);
    for (auto& r : rows) {
      for (auto& part : r.data)
        for (auto& c : part) {
          rng = rng * 1103515245u + 12345u;
          c = uint8_t(rng >> 24);
        }
      for (auto& s : r.scale) {
        rng = rng * 1103515245u + 12345u;
        s = 0.25f + float(rng >> 24) / 512.f;
      }
    }
    Vec iq(512), wt(4);
    for (auto& v : iq)
      v = (rng = rng * 1103515245u + 12345u,
           float(int(rng >> 16) - 32768) / 32768.f);
    for (auto& v : wt)
      v = (rng = rng * 1103515245u + 12345u, float(rng >> 24) / 512.f);

    Vec want;
    host_scores(iq, wt, rows, want);
    // Each iteration builds fresh data at a possibly-recycled heap address, so
    // use a distinct epoch per case: that is what a session does after a
    // restore, and it forces the device history cache to re-upload.
    Vec got = gpu.indexer_scores(iq, wt, rows.data(), history, history + 1);
    if (got.size() != want.size()) {
      std::printf("history=%5zu: kernel returned %zu of %zu\n", history,
                  got.size(), want.size());
      return 1;
    }
    size_t diff = 0;
    double worst = 0;
    for (size_t i = 0; i < want.size(); i++) {
      if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
        diff++;
        worst = std::max(worst, std::abs(double(got[i]) - double(want[i])));
      }
    }
    std::printf("history=%5zu: %zu differ (worst %.3e)\n", history, diff,
                worst);
    if (diff) {
      std::printf("FAIL: indexer scores are not bit-identical\n");
      return 1;
    }
  }
  // Shape rejection.
  try {
    (void)gpu.indexer_scores(Vec(511), Vec(4), (const void*)1, 1, 0);
    std::printf("FAIL: bad iq size accepted\n");
    return 1;
  } catch (const std::invalid_argument&) {
    std::printf("rejects bad shapes: ok\n");
  }

  // Speed at the depth that matters.
  const size_t history = 8192;
  std::vector<Row> rows(history);
  unsigned rng = 99;
  for (auto& r : rows) {
    for (auto& part : r.data)
      for (auto& c : part)
        c = uint8_t((rng = rng * 1103515245u + 12345u) >> 24);
    for (auto& s : r.scale)
      s = 0.25f + float((rng = rng * 1103515245u + 12345u) >> 24) / 512.f;
  }
  Vec iq(512, 0.01f), wt(4, 0.25f), sink;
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
  const double host = bench([&] { host_scores(iq, wt, rows, sink); });
  const double dev =
      bench([&] { (void)gpu.indexer_scores(iq, wt, rows.data(), history, 0); });
  std::printf("\n%-10s %8s %12s\n", "path", "ms", "GB/s");
  const double bytes =
      double(history) * 128;  // one code byte per candidate elem
  std::printf("%-10s %8.3f %12.2f\n", "host", host, bytes / host / 1e6);
  std::printf("%-10s %8.3f %12.2f   %5.2fx\n", "device", dev, bytes / dev / 1e6,
              host / dev);
  std::printf("PASS: indexer is bit-identical at every history length\n");
  return 0;
}
