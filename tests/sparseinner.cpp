// The indexer and attention inner loops at depth, where they dominate the
// token.
//
// INDEXER. For each of pos+1 historical candidates the engine builds a
// `float key[128]` and then calls dot() four times (one per indexer head). That
// means 4 passes over the same 128 codes: 512 table lookups per candidate when
// 128 would do, and r.scale[4] multiplied into every element instead of once at
// the end. Fusing the four heads into one pass with four accumulators is
// bit-exact -- each accumulator still sums j = 0..127 in the same order.
//
// ATTENTION. 16 heads x 2048 selected keys x 256 wide. The score pass is a
// dot per (head, key); the value pass is a rank-1 update per (head, key) over a
// 256-wide accumulator. Both are plain loops that should reach tens of GFLOP/s
// and do not.
//
// RED first: assert the bit-identity that makes the refactor safe, and a
// throughput floor the current shape cannot meet.
//
// Usage: nemochonk_sparseinner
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
float value_of(uint8_t c) {
  int e = (c >> 3) & 15;
  return (c & 128 ? -1 : 1) *
         std::ldexp(float((c & 7) + (e ? 8 : 0)), std::max(1, e) - 10);
}
struct Table {
  float v[256];
  Table() {
    for (int c = 0; c < 256; c++)
      v[c] = value_of(uint8_t(c));
  }
};
const Table kTable;

// One historical index-key row: 128 E4M3-ish codes plus their block scale.
struct Row {
  uint8_t code[128];
  float scale;
};

// Current shape: build a float[128], then four separate dots.
void score_current(const Row* rows, size_t n, const float* iq, float* out) {
  for (size_t i = 0; i < n; i++) {
    float key[128];
    for (int j = 0; j < 128; j++)
      key[j] = rows[i].scale * kTable.v[rows[i].code[j]];
    float s = 0;
    for (int h = 0; h < 4; h++) {
      float d = 0;
      for (int j = 0; j < 128; j++)
        d += key[j] * iq[128 * h + j];
      s += 0.25f * std::max(0.f, d);
    }
    out[i] = s;
  }
}

// Fused: one pass over the codes, four accumulating heads, scale applied once.
//
// The reference multiplies scale into the element before accumulating, i.e.
// sum((scale * v_j) * iq_j). Factoring scale out to sum(v_j * iq_j) * scale is
// mathematically equal but not bit-identical (measured: 9.2e-5 worst), so the
// scale stays inside the loop exactly as the reference has it.
void score_fused(const Row* rows, size_t n, const float* iq, float* out) {
  for (size_t i = 0; i < n; i++) {
    const uint8_t* c = rows[i].code;
    const float scale = rows[i].scale;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int j = 0; j < 128; j++) {
      const float v = scale * kTable.v[c[j]];
      a0 += v * iq[j];
      a1 += v * iq[128 + j];
      a2 += v * iq[256 + j];
      a3 += v * iq[384 + j];
    }
    out[i] = 0.25f * std::max(0.f, a0) + 0.25f * std::max(0.f, a1) +
             0.25f * std::max(0.f, a2) + 0.25f * std::max(0.f, a3);
  }
}

// Attention value pass: out[h][j] += score[i] * value[i][j], 256-wide.
void values_current(const float* scores, const float* values, float* out,
                    int heads, size_t keys, int width) {
  for (int h = 0; h < heads; h++)
    for (size_t i = 0; i < keys; i++)
      for (int j = 0; j < width; j++)
        out[h * width + j] += scores[i] * values[i * width + j];
}
}  // namespace

int main() {
  // Deterministic, finite inputs.
  const size_t n = 8192;
  std::vector<Row> rows(n);
  unsigned rng = 7;
  for (auto& r : rows) {
    for (auto& c : r.code) {
      rng = rng * 1103515245u + 12345u;
      c = uint8_t(rng >> 24);
    }
    r.scale = 0.5f + 0.001f * float(rng % 977);
  }
  float iq[512];
  for (int i = 0; i < 512; i++)
    iq[i] = 0.01f * float(int(i % 31) - 15);
  std::vector<float> a(n), b(n);

  score_current(rows.data(), n, iq, a.data());
  score_fused(rows.data(), n, iq, b.data());
  // Bit-identity: the fused pass keeps each head's j-order and applies scale
  // outside the dot, so this must be exact rather than close.
  size_t diff = 0;
  double worst = 0;
  for (size_t i = 0; i < n; i++) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
      diff++;
      worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
    }
  }
  std::printf("indexer fusion: %zu of %zu differ (worst %.3e)\n", diff, n,
              worst);
  if (diff) {
    std::printf("FAIL: fused indexer is not bit-identical\n");
    return 1;
  }

  const int reps = 10;
  double tc = 1e9, tf = 1e9;
  for (int i = 0; i < reps; i++) {
    auto t0 = gch::steady_clock::now();
    score_current(rows.data(), n, iq, a.data());
    tc = std::min(
        tc, gch::duration<double, std::milli>(gch::steady_clock::now() - t0)
                .count());
    t0 = gch::steady_clock::now();
    score_fused(rows.data(), n, iq, b.data());
    tf = std::min(
        tf, gch::duration<double, std::milli>(gch::steady_clock::now() - t0)
                .count());
  }
  sink += a[0] + b[0];
  std::printf("indexer current %7.3f ms   fused %7.3f ms   %5.2fx\n", tc, tf,
              tc / tf);

  // Attention value pass at the real shape.
  const int heads = 16, width = 256;
  const size_t keys = 2048;
  std::vector<float> scores(keys, 0.001f), values(keys * width, 0.5f);
  std::vector<float> out(heads * width, 0.f);
  auto tv = [&](auto&& f) {
    double best = 1e9;
    for (int i = 0; i < reps; i++) {
      std::fill(out.begin(), out.end(), 0.f);
      auto t0 = gch::steady_clock::now();
      f();
      best = std::min(
          best, gch::duration<double, std::milli>(gch::steady_clock::now() - t0)
                    .count());
    }
    sink += out[0];
    return best;
  };
  const double vcur = tv([&] {
    values_current(scores.data(), values.data(), out.data(), heads, keys,
                   width);
  });
  const double flops = 2.0 * heads * keys * width;
  std::printf("attention values %7.3f ms   %6.2f GFLOP/s\n", vcur,
              flops / (vcur * 1e-3) / 1e9);

  constexpr double kMinIndexerSpeedup = 1.5;
  if (!(tc / tf >= kMinIndexerSpeedup)) {
    std::printf("FAIL: indexer fusion %.2fx is below %.1fx\n", tc / tf,
                kMinIndexerSpeedup);
    return 2;
  }
  std::printf("PASS: indexer fusion bit-identical and %.2fx faster\n", tc / tf);
  return 0;
}
