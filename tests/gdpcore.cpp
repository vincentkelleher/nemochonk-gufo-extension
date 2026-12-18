// Parity and speed gate for the GDP recurrence kernel (src/gdp_core.hip).
//
// Runs the host recurrence (an inline copy of Engine::gdp_rest's head loop,
// same order) and the device kernel on identical inputs, and requires
// BIT-IDENTICAL outputs and updated state. Then times both at layer shape.
//
// Usage: nemochonk_gdpcore
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "gdp_core.hpp"
using namespace nano;
namespace gch = std::chrono;
namespace {
uint16_t pack(float f) {
  auto u = std::bit_cast<uint32_t>(f);
  return uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16);
}
float bf(float x) {
  return std::bit_cast<float>(uint32_t(pack(x)) << 16);
}
float sig(float x) {
  return 1.f / (1.f + std::exp(-x));
}
void unit(float* x, int n) {
  float s = 0;
  for (int i = 0; i < n; i++)
    s += x[i] * x[i];
  const float f = 1.f / std::sqrt(s + 1e-6f);
  for (int i = 0; i < n; i++)
    x[i] *= f;
}
volatile double sink = 0;
template<class F>
double median_ms(int reps, F&& f) {
  f();
  std::vector<double> v;
  for (int i = 0; i < reps; i++) {
    const auto t0 = gch::steady_clock::now();
    f();
    v.push_back(gch::duration<double, std::milli>(gch::steady_clock::now() - t0)
                    .count());
  }
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

int main() {
  // Layer-shaped inputs, seeded.
  const int heads = 24, rows = 64, width = 128, keys = 72;
  Vec q(heads * width), k(keys * width), v(keys * 64), gate(heads * rows);
  Vec decay(heads), a(heads), beta(keys);
  unsigned rng = 31337;
  auto next = [&]() -> float {
    rng = rng * 1103515245u + 12345u;
    return float(int(rng >> 16) - 32768) / 20000.f;
  };
  for (auto& e : q)
    e = next();
  for (auto& e : k)
    e = next();
  for (auto& e : v)
    e = next();
  for (auto& e : gate)
    e = next();
  for (auto& e : decay)
    e = next();
  for (auto& e : a)
    e = next();
  for (auto& e : beta)
    e = next();
  // Host-side scalars: identical math to gdp_rest.
  Vec retain(heads), sigbeta(keys), siggate(heads * rows);
  for (int h = 0; h < heads; h++) {
    const float d = decay[h] + 0.f;  // dt_bias folded: bias[h]
    retain[h] =
        std::exp(-std::exp(a[h]) *
                 (std::max(d, 0.f) + std::log1p(std::exp(-std::abs(d)))));
  }
  for (int j = 0; j < keys; j++)
    sigbeta[j] = sig(beta[j]);
  for (int i = 0; i < heads * rows; i++)
    siggate[i] = sig(gate[i]);
  // Unit-normalize q and each key exactly as the engine does (in place).
  for (int h = 0; h < heads; h++)
    unit(q.data() + width * h, width);
  for (int j = 0; j < keys; j++)
    unit(k.data() + width * j, width);

  // Two copies of the state: host reference and device.
  std::vector<float> mat(heads * rows * width), mat2;
  for (auto& e : mat)
    e = next() * 0.01f;
  mat2 = mat;

  // ---- Host reference (inline copy of gdp_rest's head loop) ----
  Vec out(1536);
  {
    float (*m)[rows][width] =
        reinterpret_cast<float (*)[rows][width]>(mat.data());
    for (int h = 0; h < heads; h++) {
      const float* query = q.data() + width * h;
      for (int r = 0; r < rows; r++) {
        auto& mem = m[h][r];
        for (float& e : mem)
          e *= retain[h];
        for (int j = 3 * h; j < 3 * h + 3; j++) {
          const float* key = k.data() + width * j;
          float d = 0;
          for (int i = 0; i < width; i++)
            d += key[i] * mem[i];
          const float delta = sigbeta[j] * (v[64 * j + r] - d);
          for (int i = 0; i < width; i++)
            mem[i] += delta * key[i];
        }
        float o = 0;
        for (int i = 0; i < width; i++)
          o += query[i] * mem[i];
        const int i = h * rows + r;
        out[i] = bf(o / std::sqrt(128.f)) * gate[i] * siggate[i];
        sink += out[i];
      }
    }
  }

  // ---- Device kernel ----
  GdpCoreDevice dev;
  void* matrix_dev = nullptr;
  if (hipMalloc(&matrix_dev, mat.size() * sizeof(float)) != hipSuccess)
    return 1;
  if (hipMemcpy(matrix_dev, mat2.data(), mat.size() * 4,
                hipMemcpyHostToDevice) != hipSuccess)
    return 1;
  const Vec out_dev =
      dev.run(q, k, v, gate, retain, sigbeta, siggate, matrix_dev);
  // Bit-identity: outputs and the updated matrix.
  size_t diff = 0;
  if (out_dev.size() != out.size())
    throw std::runtime_error("output size mismatch");
  for (size_t i = 0; i < out.size(); i++)
    if (std::memcmp(&out[i], &out_dev[i], 4))
      diff++;
  std::vector<float> mat_back(mat.size());
  if (hipMemcpy(mat_back.data(), matrix_dev, mat.size() * 4,
                hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  size_t mdiff = 0;
  for (size_t i = 0; i < mat.size(); i++)
    if (std::memcmp(&mat[i], &mat_back[i], 4))
      mdiff++;
  std::printf("outputs: %zu of %zu differ   matrix: %zu of %zu differ\n", diff,
              out.size(), mdiff, mat.size());
  if (diff || mdiff) {
    std::printf("FAIL: device recurrence is not bit-identical\n");
    return 1;
  }
  std::printf("PASS: device recurrence bit-identical (outputs + state)\n");

  // ---- Timing at layer shape ----
  const double host_ms = median_ms(50, [&] {
    float (*m)[rows][width] =
        reinterpret_cast<float (*)[rows][width]>(mat.data());
    for (int h = 0; h < heads; h++) {
      const float* query = q.data() + width * h;
      for (int r = 0; r < rows; r++) {
        auto& mem = m[h][r];
        for (float& e : mem)
          e *= retain[h];
        for (int j = 3 * h; j < 3 * h + 3; j++) {
          const float* key = k.data() + width * j;
          float d = 0;
          for (int i = 0; i < width; i++)
            d += key[i] * mem[i];
          const float delta = sigbeta[j] * (v[64 * j + r] - d);
          for (int i = 0; i < width; i++)
            mem[i] += delta * key[i];
        }
        float o = 0;
        for (int i = 0; i < width; i++)
          o += query[i] * mem[i];
        sink += o;
      }
    }
  });
  const double dev_ms = median_ms(50, [&] {
    (void)dev.run(q, k, v, gate, retain, sigbeta, siggate, matrix_dev);
  });
  std::printf(
      "host %.4f ms/layer (x32 = %.2f)   device %.4f ms/layer "
      "(x32 = %.2f)   %.1fx\n",
      host_ms, host_ms * 32, dev_ms, dev_ms * 32, host_ms / dev_ms);
  (void)hipFree(matrix_dev);
  std::printf("sink %.6f\n", double(sink));
  return 0;
}
