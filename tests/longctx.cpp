// Profile the engine at LONG context, where the sparse path turns on.
//
// Every earlier measurement ran at ~25-50 tokens, i.e. below the 2048-token
// indexer threshold, so the expensive path never executed. Above it, per sparse
// layer per token the engine:
//   - dequantizes every historical index key   O(pos)
//   - ranks pos+1 candidates and keeps 2048
//   - gathers 2048 x 256 K and V, dequantizing element by element
//   - runs 16 heads x 2048 x 256 attention
// and it does that on 8 layers. This measures each part at 2047/2048/4096/8192
// so the scaling is visible instead of guessed.
//
// Usage: nemochonk_longctx MODEL_DIR [positions...]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

#include "engine.hpp"

using namespace nano;
namespace gch = std::chrono;
volatile double sink = 0;

namespace {
template<class F>
double ms_per(int reps, F&& f) {
  f();
  double best = 1e9;
  for (int i = 0; i < reps; i++) {
    const auto t0 = gch::steady_clock::now();
    f();
    const auto t1 = gch::steady_clock::now();
    best = std::min(best, gch::duration<double, std::milli>(t1 - t0).count());
  }
  return best;
}
// The engine's per-element dequantizer, reproduced so it can be priced alone.
float value_of(uint8_t c) {
  int e = (c >> 3) & 15;
  return (c & 128 ? -1 : 1) *
         std::ldexp(float((c & 7) + (e ? 8 : 0)), std::max(1, e) - 10);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: nemochonk_longctx MODEL [positions...]\n";
    return 2;
  }
  Engine engine(argv[1]);
  // Measure the best configuration: grouped experts and the device attention.
  engine.grouped_experts = true;
  engine.gpu_attention = true;
  std::vector<size_t> positions;
  for (int i = 2; i < argc; i++)
    positions.push_back(std::strtoul(argv[i], nullptr, 10));
  if (positions.empty())
    positions = {2047, 2048, 4096, 8191};

  // Fill a history so the indexer has real rows to scan, using the engine's own
  // quantizer so the codes are representative.
  std::printf("%8s %12s %12s %12s %12s %10s\n", "pos", "sparse ms",
              "indexer ms", "gather ms", "attn ms", "GB/s");
  const size_t maxpos = *std::max_element(positions.begin(), positions.end());
  Vec x(dim);
  for (size_t i = 0; i < dim; i++)
    x[i] = float(int(i % 29) - 14) / 17.f;

  State st(maxpos + 8);
  // Synthesize rows directly: put() writes the same 5-part codes the engine
  // writes, so the scan sees realistic data without running 8000 forwards.
  Vec kv(4608);
  for (size_t r = 0; r < st.rows.size(); r++) {
    for (int i = 0; i < 4608; i++)
      kv[i] = float(int((r * 7 + i * 3) % 61) - 30) / 29.f;
    auto& row = st.rows[r].layers[0];
    // k (parts 0,1), v (parts 2,3), index key (part 4)
    for (int part = 0; part < 5; part++) {
      const float* src = kv.data() + part * 128;
      float s = 0;
      for (int j = 0; j < 128; j++)
        s = std::max(s, std::abs(src[j]));
      s = s ? std::exp2(std::ceil(std::log2(s / 448.f))) : 1;
      row.scale[part] = s;
      for (int j = 0; j < 128; j++) {
        float v = fp8(src[j] / s);
        float a = std::abs(v);
        int e = std::max(-6, std::ilogb(a));
        row.data[part][j] =
            uint8_t((v < 0 ? 128 : 0) |
                    ((e + 6) * 8 + int(std::nearbyint(std::ldexp(a, 3 - e)))));
      }
    }
  }

  const int reps = 5;
  for (size_t pos : positions) {
    st.p->position = pos;
    const double whole = ms_per(reps, [&] {
      auto y = engine.sparse(st, 0, "layers.5.attention.", x);
      sink += y[0];
    });

    // Price the indexer scan alone at this position.
    const bool live = pos >= 2048;
    double indexer = 0, gather = 0, attn = 0;
    if (live) {
      indexer = ms_per(reps, [&] {
        Vec scores(pos + 1, 0.f);
        float iq[512];
        for (int i = 0; i < 512; i++)
          iq[i] = 0.01f * float(i % 13);
        for (size_t i = 0; i <= pos; i++) {
          auto& r = st.rows[i].layers[0];
          float key[128];
          for (int j = 0; j < 128; j++)
            key[j] = r.scale[4] * value_of(r.data[4][j]);
          for (int h = 0; h < 4; h++) {
            float d = 0;
            for (int j = 0; j < 128; j++)
              d += key[j] * iq[128 * h + j];
            scores[i] += 0.25f * std::max(0.f, d);
          }
        }
        auto ids = best(scores, 2048);
        sink += ids[0];
      });
      const size_t sel = 2048;
      gather = ms_per(reps, [&] {
        Vec keys(256 * sel), values(keys.size());
        for (size_t i = 0; i < sel; i++) {
          auto& r = st.rows[i].layers[0];
          for (int j = 0; j < 256; j++) {
            keys[256 * i + j] =
                r.scale[j / 128] * value_of(r.data[j / 128][j % 128]);
            values[256 * i + j] =
                r.scale[2 + j / 128] * value_of(r.data[2 + j / 128][j % 128]);
          }
        }
        sink += keys[0] + values[0];
      });
      attn = ms_per(reps, [&] {
        Vec keys(256 * sel, 0.01f), values(keys.size(), 0.02f), out(4096, 0.f);
        Vec scores(sel);
        Vec q(4096, 0.01f);
        for (int h = 0; h < 16; h++) {
          for (size_t i = 0; i < sel; i++) {
            float d = 0;
            for (int j = 0; j < 256; j++)
              d += q[256 * h + j] * keys[256 * i + j];
            scores[i] = d / 16;
          }
          float m = *std::max_element(scores.begin(), scores.end()), s = 0;
          for (float& a : scores) {
            a = std::exp(a - m);
            s += a;
          }
          for (size_t i = 0; i < sel; i++)
            for (int j = 0; j < 256; j++)
              out[h * 256 + j] += scores[i] * values[256 * i + j];
        }
        sink += out[0];
      });
    }
    // "Useful" bytes: what the layer must stream. At long context the indexer
    // reads one 128-byte key row per candidate, per layer.
    const double useful = double(pos + 1) * 128 + 2048.0 * 256 * 2;
    std::printf("%8zu %12.2f %12.2f %12.2f %12.2f %10.1f\n", pos, whole,
                indexer, gather, attn, useful / (whole * 1e6));
  }
  std::printf("\nempty-pass sink %.6f\n", double(sink));
  return 0;
}
