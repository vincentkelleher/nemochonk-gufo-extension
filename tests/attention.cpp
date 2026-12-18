// Attention at depth: the loop nest re-reads every value row 16 times.
//
// Engine::sparse accumulates with heads outermost:
//
//   for h in 16:
//     scores[h][i] = dot(q[h], keys[i]) / 16       (softmax over i)
//     for i in 2048: out[h] += scores[h][i] * values[i]
//
// so the 2 MiB `values` buffer is streamed 16 times per layer per token.
// Turning the nest inside out -- keys outermost, heads innermost -- reads
// values[i] once and applies it to all 16 output rows:
//
//   for i in 2048:
//     for h in 16: out[h] += scores[h][i] * values[i]
//
// Each out[h][j] still accumulates over i in increasing order, so the result is
// bit-identical; only the memory order changes. The softmax pass has to run for
// all heads before the loop, which needs 16 x 2048 scores resident (128 KiB).
//
// RED first: assert bit-identity, then require a real speedup -- the naive nest
// cannot meet it.
//
// Usage: nemochonk_attention
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace gch = std::chrono;
volatile double sink = 0;

namespace {
constexpr int kHeads = 16, kWidth = 256;
constexpr size_t kKeys = 2048;

// Heads outermost, exactly as Engine::sparse does it today.
void value_heads_outer(const float* scores, const float* values, float* out) {
  for (int h = 0; h < kHeads; h++)
    for (size_t i = 0; i < kKeys; i++)
      for (int j = 0; j < kWidth; j++)
        out[h * kWidth + j] += scores[h * kKeys + i] * values[i * kWidth + j];
}
// Keys outermost: each value row is read once for all heads.
void value_keys_outer(const float* scores, const float* values, float* out) {
  for (size_t i = 0; i < kKeys; i++) {
    const float* v = values + i * kWidth;
    for (int h = 0; h < kHeads; h++) {
      const float s = scores[h * kKeys + i];
      float* o = out + h * kWidth;
      for (int j = 0; j < kWidth; j++)
        o[j] += s * v[j];
    }
  }
}
// Two heads at a time from the same value row: fewer passes over out[] while
// still reading each value row once.
void value_keys_outer2(const float* scores, const float* values, float* out) {
  for (size_t i = 0; i < kKeys; i++) {
    const float* v = values + i * kWidth;
    for (int h = 0; h < kHeads; h += 2) {
      const float s0 = scores[h * kKeys + i];
      const float s1 = scores[(h + 1) * kKeys + i];
      float* o0 = out + h * kWidth;
      float* o1 = out + (h + 1) * kWidth;
      for (int j = 0; j < kWidth; j++) {
        o0[j] += s0 * v[j];
        o1[j] += s1 * v[j];
      }
    }
  }
}
}  // namespace

int main() {
  // Deterministic, finite, and shaped like the real tensors.
  std::vector<float> scores(size_t(kHeads) * kKeys);
  unsigned rng = 99;
  for (auto& s : scores) {
    rng = rng * 1103515245u + 12345u;
    s = 0.5f * float(rng >> 20) / float(1u << 12);  // 0..~0.5
  }
  std::vector<float> values(kKeys * kWidth);
  for (auto& v : values) {
    rng = rng * 1103515245u + 12345u;
    v = float(int(rng >> 20) - 2048) / 2048.f;
  }

  std::vector<float> a(kHeads * kWidth, 0.f), b(a), c(a);
  value_heads_outer(scores.data(), values.data(), a.data());
  value_keys_outer(scores.data(), values.data(), b.data());
  value_keys_outer2(scores.data(), values.data(), c.data());

  // Bit-identity: the accumulation order per output element is unchanged.
  const size_t bytes = a.size() * sizeof(float);
  const bool same1 = std::memcmp(a.data(), b.data(), bytes) == 0;
  const bool same2 = std::memcmp(a.data(), c.data(), bytes) == 0;
  double worst = 0;
  for (size_t i = 0; i < a.size(); i++)
    worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
  std::printf("keys-outer identical: %s  two-head: %s  worst diff %.3e\n",
              same1 ? "yes" : "NO", same2 ? "yes" : "NO", worst);
  if (!same1 || !same2) {
    std::printf("FAIL: reordered nest is not bit-identical\n");
    return 1;
  }

  const int reps = 10;
  auto best = [&](auto&& f) {
    double ms = 1e9;
    for (int i = 0; i < reps; i++) {
      std::fill(a.begin(), a.end(), 0.f);
      const auto t0 = gch::steady_clock::now();
      f();
      ms = std::min(
          ms, gch::duration<double, std::milli>(gch::steady_clock::now() - t0)
                  .count());
    }
    return ms;
  };
  const double t0 =
      best([&] { value_heads_outer(scores.data(), values.data(), a.data()); });
  const double t1 =
      best([&] { value_keys_outer(scores.data(), values.data(), a.data()); });
  const double t2 =
      best([&] { value_keys_outer2(scores.data(), values.data(), a.data()); });
  sink += a[0];

  const double streamed = double(kHeads) * kKeys * kWidth * sizeof(float);
  const double once = double(kKeys) * kWidth * sizeof(float);
  std::printf("%-18s %7.3f ms   %7.2f GiB moved   %7.2f GB/s\n", "heads-outer",
              t0, streamed / 2.0 / 2.0 / 1024 / 1024, streamed / t0 / 1e6);
  std::printf("%-18s %7.3f ms   %7.2f GiB moved   %7.2f GB/s   %5.2fx\n",
              "keys-outer", t1, once / 2.0 / 2.0 / 1024 / 1024, once / t1 / 1e6,
              t0 / t1);
  std::printf("%-18s %7.3f ms                                        %5.2fx\n",
              "keys-outer-2", t2, t0 / t2);

  constexpr double kMinSpeedup = 1.5;
  if (!(t0 / t1 >= kMinSpeedup)) {
    std::printf("FAIL: keys-outer %.2fx is below %.1fx\n", t0 / t1,
                kMinSpeedup);
    return 2;
  }
  std::printf("PASS: bit-identical and %.2fx faster on the value pass\n",
              t0 / t1);
  return 0;
}
