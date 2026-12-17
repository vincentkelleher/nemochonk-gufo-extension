#include <hip/hip_runtime.h>

#include <stdexcept>
#include <unordered_map>

#include "device.hpp"
namespace nano {
namespace {
void check(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
struct Buffer {
  void* p = nullptr;
  explicit Buffer(size_t n) { check(hipMalloc(&p, n)); }
  Buffer(const Buffer&) = delete;
  ~Buffer() {
    if (p)
      (void)hipFree(p);
  }
  void upload(const void* src, size_t n) {
    check(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
  }
};
__device__ float e4m3(float x) {
  float a = fminf(fabsf(x), 448.f);
  int exponent = max(int((__float_as_uint(a) >> 23) & 255) - 127, -6);
  float unit = __uint_as_float(unsigned(exponent + 124) << 23);
  return copysignf(nearbyintf(a / unit) * unit, x);
}
__device__ float e2m1(unsigned code) {
  const float lut[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  return (code & 8 ? -1.f : 1.f) * lut[code & 7];
}
// Materialize rounded operands once for non-expert projections only.
__global__ void scale_weights(uint16_t* w, const float* scale, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
    float s = scale[i / 32];
    float v = __uint_as_float(unsigned(w[i]) << 16);
    w[i] = uint16_t(__float_as_uint(s == 0 ? 0 : e4m3(v / s) * s) >> 16);
  }
}
template<bool expert>
__global__ void mv(const void* w, const uint8_t* scale, const float* x,
                   float* y, int cols) {
  int row = blockIdx.x, t = threadIdx.x;
  float sum = 0;
  if constexpr (expert) {
    for (int i = t; i < cols / 2; i += 128) {
      int k = row * (cols / 2) + i;
      unsigned q = static_cast<const uint8_t*>(w)[k];
      float s = __uint_as_float(unsigned(scale[k / 16]) << 23);
      sum += s * (e2m1(q) * x[2 * i] + e2m1(q >> 4) * x[2 * i + 1]);
    }
  } else {
    for (int i = t; i < cols; i += 128) {
      float val = __uint_as_float(
          unsigned(static_cast<const uint16_t*>(w)[row * cols + i]) << 16);
      sum += val * x[i];
    }
  }
  __shared__ float partial[128];
  partial[t] = sum;
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (t < stride)
      partial[t] += partial[t + stride];
    __syncthreads();
  }
  if (t == 0)
    y[row] = partial[0];
}
}  // namespace
struct Device::Storage {
  Buffer x{12288 * 4}, y{262144 * 4}, packed{4096 * 384},
      scales{12288 * 96 * 4};
  std::unordered_map<const void*, Buffer> dense;
  size_t bytes = 0;
  template<bool expert>
  Vec run(const void* w, int rows, const Vec& v) {
    if (v.size() > 12288 || rows > 262144 || rows <= 0)
      throw std::invalid_argument("invalid projection");
    x.upload(v.data(), v.size() * 4);
    mv<expert><<<rows, 128>>>(w, static_cast<uint8_t*>(scales.p),
                              static_cast<float*>(x.p),
                              static_cast<float*>(y.p), int(v.size()));
    check(hipGetLastError());
    Vec out(rows);
    check(hipMemcpy(out.data(), y.p, rows * 4, hipMemcpyDeviceToHost));
    return out;
  }
};
Device::Device() : buffers(std::make_unique<Storage>()) {}
Device::~Device() = default;
size_t Device::resident() const {
  return buffers->bytes;
}
Vec Device::dense(const void* w, const float* s, int rows, const Vec& x) {
  auto& b = *buffers;
  size_t n = x.size() * rows;
  if (s && (n % 32 || n > 12288 * 3072))
    throw std::invalid_argument("invalid block scales");
  auto [it, inserted] = b.dense.try_emplace(w, 2 * n);
  if (inserted) {
    try {
      it->second.upload(w, n * 2);
      if (s) {
        b.scales.upload(s, n / 32 * 4);
        scale_weights<<<(n + 255) / 256, 256>>>(
            static_cast<uint16_t*>(it->second.p),
            static_cast<float*>(b.scales.p), int(n));
        check(hipGetLastError());
      }
      b.bytes += 2 * n;
    } catch (...) {
      b.dense.erase(it);
      throw;
    }
  }
  return b.run<false>(it->second.p, rows, x);
}
Vec Device::expert(const void* w, const void* scale, int rows, const Vec& x) {
  auto& b = *buffers;
  size_t n = rows * x.size();
  if (x.size() % 32 || n > 4096 * 768)
    throw std::invalid_argument("invalid packed matrix");
  b.packed.upload(w, n / 2);
  b.scales.upload(scale, n / 32);
  return b.run<true>(b.packed.p, rows, x);
}
}  // namespace nano
