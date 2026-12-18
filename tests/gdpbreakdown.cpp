// Break one GDP layer into projections vs the scalar recurrence.
//
// `phases` puts a GDP layer at 1.62 ms. Its projections are 117.56 MiB, which
// at the 223 GB/s the device reaches on 3072x3072 should be ~0.53 ms. The
// remainder must be the 24-head x 64-row recurrence, the causal convolutions
// and the per-head norms — all scalar host work.
//
// Every result here is accumulated and printed so the optimiser cannot delete
// the loop; an earlier attempt reported 0.02 us for 4096 elements because it
// could.
//
// Usage: nemochonk_gdpbreakdown MODEL_DIR
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

#include "engine.hpp"

using namespace nano;
namespace gch = std::chrono;

namespace {
volatile double sink = 0;
template<class F>
double median_us(int reps, F&& f) {
  f();
  std::vector<double> v;
  v.reserve(reps);
  for (int i = 0; i < reps; i++) {
    const auto t0 = gch::steady_clock::now();
    f();
    const auto t1 = gch::steady_clock::now();
    v.push_back(gch::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
float sig(float x) {
  return 1.f / (1.f + std::exp(-x));
}
uint16_t pack(float f) {
  auto u = std::bit_cast<uint32_t>(f);
  return uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16);
}
float bf(float x) {
  const uint16_t p = pack(x);
  return std::bit_cast<float>(uint32_t(p) << 16);
}
float dot(const float* a, const float* b, size_t n) {
  float s = 0;
  for (size_t i = 0; i < n; ++i)
    s += a[i] * b[i];
  return s;
}
void unit(float* x, int n) {
  float f = 1 / std::sqrt(dot(x, x, n) + 1e-6f);
  for (int j = 0; j < n; ++j)
    x[j] *= f;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: nemochonk_gdpbreakdown MODEL\n";
    return 2;
  }
  Engine engine(argv[1]);
  const std::string p = "layers.0.attention.";
  const int reps = 20;

  // Projections only, through the engine's own path.
  Vec x(dim);
  for (size_t i = 0; i < dim; i++)
    x[i] = float(int(i % 31) - 15) / 17.f;
  const char* names[] = {"wq",      "wk",     "wv", "wo_gate",
                         "w_decay", "w_beta", "wo"};
  double proj_us = 0;
  std::printf("%-10s %10s %10s\n", "projection", "MiB", "us");
  for (const char* n : names) {
    const std::string full = p + n;
    const auto& t = engine.weights.at(full + ".weight");
    // `wo` takes the 1536-wide head output; give it the right width.
    Vec in = t.cols == 1536 ? Vec(1536, 0.01f) : x;
    const double us = median_us(reps, [&] {
      auto y = engine.project(full, in);
      sink += y[0];
    });
    proj_us += us;
    std::printf("%-10s %10.2f %10.2f\n", n, double(t.bytes) / (1 << 20), us);
  }
  const double proj_bytes =
      double(engine.weights.at(p + "wq.weight").bytes +
             engine.weights.at(p + "wk.weight").bytes +
             engine.weights.at(p + "wv.weight").bytes +
             engine.weights.at(p + "wo_gate.weight").bytes +
             engine.weights.at(p + "w_decay.weight").bytes +
             engine.weights.at(p + "w_beta.weight").bytes +
             engine.weights.at(p + "wo.weight").bytes);
  std::printf("\nprojections total %.2f ms over %.2f MiB = %.1f GB/s\n",
              proj_us / 1000, proj_bytes / (1 << 20),
              proj_bytes / (proj_us / 1e6) / 1e9);

  // Whole layer through the engine.
  GDP gdp{};
  // Finite representative history so the convolutions see real arithmetic.
  for (int k = 0; k < 3; k++)
    for (size_t i = 0; i < 3 * dim; i++)
      gdp.conv[k][i] = uint16_t(0x3f00 + ((i * 7 + k * 131) % 0xff));
  const double layer_us = median_us(reps, [&] {
    auto y = engine.gdp(gdp, p, x, 8);
    sink += y[0];
  });
  std::printf("whole GDP layer      %.2f ms\n", layer_us / 1000);
  std::printf("  projections        %.2f ms  (%.0f%%)\n", proj_us / 1000,
              proj_us / layer_us * 100);
  std::printf("  scalar remainder   %.2f ms  (%.0f%%)\n",
              (layer_us - proj_us) / 1000,
              (layer_us - proj_us) / layer_us * 100);
  std::printf(
      "x32 layers: layer %.1f ms, projections %.1f ms, remainder %.1f ms\n",
      layer_us / 1000 * 32, proj_us / 1000 * 32,
      (layer_us - proj_us) / 1000 * 32);

  // The recurrence alone, at the exact shape and update count.
  float (*mat)[64][128] = new float[24][64][128];
  for (int h = 0; h < 24; h++)
    for (int r = 0; r < 64; r++)
      for (int i = 0; i < 128; i++)
        mat[h][r][i] = 0.001f * float(h + r + i + 1);
  Vec q(3072, 0.01f), k(9216, 0.01f), v(4608, 0.01f), gate(1536, 0.01f);
  Vec beta(72, 0.01f), decay(24, 0.01f), dbias(24, 0.01f), ow(1536, 1.f);
  const double rec_us = median_us(reps, [&] {
    Vec out(1536, 0.f);
    for (int h = 0; h < 24; h++) {
      float d = decay[h] + dbias[h];
      float retain =
          std::exp(-std::exp(0.01f) *
                   (std::max(d, 0.f) + std::log1p(std::exp(-std::abs(d)))));
      auto* query = q.data() + 128 * h;
      unit(query, 128);
      for (int j = 3 * h; j < 3 * h + 3; j++) {
        auto key = k.data() + j * 128;
        unit(key, 128);
      }
      for (int r = 0; r < 64; r++) {
        auto& mem = mat[h][r];
        for (float& e : mem)
          e *= retain;
        for (int j = 3 * h; j < 3 * h + 3; j++) {
          auto key = k.data() + 128 * j;
          float delta = sig(beta[j]) * (v[64 * j + r] - dot(key, mem, 128));
          for (int i = 0; i < 128; i++)
            mem[i] += delta * key[i];
        }
        int i = h * 64 + r;
        out[i] = dot(query, mem, 128) * gate[i] * sig(gate[i]);
      }
      // per-head RMS norm, as the engine does it
      float mu = 0, ss = 0;
      float* src = out.data() + 64 * h;
      for (int i = 0; i < 64; i++) {
        mu += src[i];
        ss += src[i] * src[i];
      }
      mu /= 64;
      float f = 1 / std::sqrt(ss / 64 + 1e-5f);
      for (int i = 0; i < 64; i++)
        src[i] = (src[i] * f) * ow[64 * h + i];
      sink += src[0] + mu;
    }
  });
  delete[] mat;
  std::printf("recurrence only      %.2f ms  (x32 = %.1f ms)\n", rec_us / 1000,
              rec_us / 1000 * 32);

  // The convolutions alone, at the real shapes, through the same lambda the
  // engine runs (history ring + taps + silu + BF16 round-trip).
  {
    GDP g2{};
    for (int k = 0; k < 3; k++)
      for (size_t i = 0; i < 3 * dim; i++)
        g2.conv[k][i] = uint16_t(0x3f00 + ((i * 7 + k * 131) % 0xff));
    const size_t fq = 3072 * 4, fk = 9216 * 4, fv = 4608 * 4;
    std::vector<Vec> taps{Vec(fq), Vec(fk), Vec(fv)};
    unsigned rng = 5;
    for (auto& t : taps)
      for (auto& e : t) {
        rng = rng * 1103515245u + 12345u;
        e = float(int(rng >> 16) / 65536 - 128) / 900.f;
      }
    const double conv_us = median_us(reps, [&] {
      Vec zz[3] = {Vec(3072, 0.02f), Vec(9216, 0.02f), Vec(4608, 0.02f)};
      for (int which = 0; which < 3; which++) {
        auto& z = zz[which];
        const size_t n = z.size();
        const size_t offset = which == 0 ? 0 : (which == 1 ? 3072 : 12288);
        const auto h0 = g2.conv[8 % 3];
        const auto h1 = g2.conv[(8 + 1) % 3];
        const auto h2 = g2.conv[(8 + 2) % 3];
        uint16_t* out_row = g2.conv[8 % 3];
        const Vec& f = taps[which];
        for (size_t i = 0; i < n; i++) {
          const float prev = bf(h1[offset + i]);
          const float sum =
              z[i] * f[4 * i + 3] + bf(h0[offset + i]) * f[4 * i] +
              prev * f[4 * i + 1] + bf(h2[offset + i]) * f[4 * i + 2];
          out_row[offset + i] = pack(z[i]);
          z[i] = sig(sum) * sum;
          sink += z[i];
        }
      }
    });
    std::printf("convolutions only   %.2f ms  (x32 = %.1f ms)\n",
                conv_us / 1000, conv_us / 1000 * 32);
  }
  // The per-head norm alone.
  {
    Vec out(1536, 0.03f), ow(1536, 1.f);
    const double norm_us = median_us(reps, [&] {
      for (int h = 0; h < 24; h++) {
        float mu = 0, ss = 0;
        float* src = out.data() + 64 * h;
        for (int i = 0; i < 64; i++) {
          mu += src[i];
          ss += src[i] * src[i];
        }
        mu /= 64;
        float f = 1 / std::sqrt(ss / 64 + 1e-5f);
        for (int i = 0; i < 64; i++)
          src[i] = (src[i] * f) * ow[64 * h + i];
      }
      sink += out[0];
    });
    std::printf("o-norm only         %.2f ms  (x32 = %.1f ms)\n",
                norm_us / 1000, norm_us / 1000 * 32);
  }

  std::printf("\nsink %.6f\n", double(sink));
  return 0;
}
