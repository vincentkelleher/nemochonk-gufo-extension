// GdpCore device kernel: the Householder recurrence of one GDP layer, on the
// device, designed for bit-identity against Engine::gdp_rest's host loop.
//
// Why this can be exact where the attention kernel could not: every
// transcendental (retain, sig(beta), sig(gate)) is computed on the HOST with
// std::exp and uploaded as plain floats, and the inner 128-loops are
// sequential FMAs — with -ffp-contract=off, a*b+c is one fma on both sides.
// The state matrix is read from and written back to plain device memory, one
// thread per (head, row), so each row's serial chain runs in the identical
// element order the host pool worker used.
//
// NOT yet wired into the engine: this is the parity gate for the Phase 3
// design (device-resident GDP state). The engine's `Private` stays the
// authority; the kernel would operate on a device mirror with the state
// uploaded on first use and after cache restores, and downloaded for cache
// capture.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "device.hpp"
#include "gdp_core.hpp"

namespace nano {
namespace {
void check(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
constexpr int kHeads = 24, kRowsPerHead = 64, kWidth = 128;
constexpr int kKeys = 72;  // 3 Householder keys per head
[[maybe_unused]] constexpr int kKeysUnused = kKeys;
constexpr float kSqrt = 11.313708498984761f;  // sqrt(128)
// Readout: host does bf(dot/sqrt(128)) * gate * sig(gate). bf is the BF16
__device__ __forceinline__ float bf16(float x) {
  const unsigned u = __float_as_uint(x);
  return __uint_as_float(((u + 32767u + ((u >> 16) & 1u)) >> 16) << 16);
}
// One thread per (head, row). Sequential 128-wide chains, identical order.
__global__ void gdp_recurrence(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate,
    const float* __restrict__ retain, const float* __restrict__ sigbeta,
    const float* __restrict__ siggate, float* __restrict__ matrix,
    float* __restrict__ out) {
  const int h = blockIdx.x;   // head
  const int r = threadIdx.x;  // row within the head
  float* mem = matrix + (size_t(h) * kRowsPerHead + r) * kWidth;
  const float rt = retain[h];
  for (int i = 0; i < kWidth; i++)
    mem[i] *= rt;
  const float* query = q + kWidth * h;
  for (int jj = 0; jj < 3; jj++) {
    const int j = 3 * h + jj;
    const float* key = k + kWidth * j;
    float d = 0.f;
    for (int i = 0; i < kWidth; i++)
      d += key[i] * mem[i];  // sequential, -ffp-contract=off => fma chain
    const float delta = sigbeta[j] * (v[64 * j + r] - d);
    for (int i = 0; i < kWidth; i++)
      mem[i] += delta * key[i];
  }
  float o = 0.f;
  for (int i = 0; i < kWidth; i++)
    o += query[i] * mem[i];
  const int i_out = h * kRowsPerHead + r;
  out[i_out] = bf16(o / kSqrt) * gate[i_out] * siggate[i_out];
}
}  // namespace

// Host-side wrapper compiled into the HIP library (this whole file is built
// with -x hip, so the engine only sees the declaration via gdp_core.hpp).
//
// Per-call state round trip: upload the host matrix, run the kernel,
// download the updated matrix. The host `Private` stays the single
// authority — Gufo cache capture, the runner's rollback snapshot and tests
// that copy state directly all observe the same bytes, so no epoch or
// mirror-invalidation protocol is needed. The round trip costs ~0.12 ms per
// layer against the 0.46 ms host recurrence it replaces; device-resident
// mirrors can land later behind this same seam.
constexpr size_t kMatrixFloats = size_t(kHeads) * kRowsPerHead * kWidth;
struct GdpCoreDeviceImpl {
  void* scratch = nullptr;
  void* matrix_dev = nullptr;
  ~GdpCoreDeviceImpl() {
    if (scratch)
      (void)hipFree(scratch);
    if (matrix_dev)
      (void)hipFree(matrix_dev);
  }
  Vec run(const Vec& q, const Vec& k, const Vec& v, const Vec& gate,
          const Vec& retain, const Vec& sigbeta, const Vec& siggate,
          float* host_matrix) {
    if (!matrix_dev)
      check(hipMalloc(&matrix_dev, kMatrixFloats * sizeof(float)));
    check(hipMemcpy(matrix_dev, host_matrix, kMatrixFloats * sizeof(float),
                    hipMemcpyHostToDevice));
    const size_t floats = q.size() + k.size() + v.size() + gate.size() +
                          retain.size() + sigbeta.size() + siggate.size() +
                          1536;
    if (!scratch)
      check(hipMalloc(&scratch, floats * sizeof(float)));
    float* base = static_cast<float*>(scratch);
    float* p = base;
    auto put = [&](const Vec& x) {
      check(hipMemcpy(p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
      p += x.size();
    };
    put(q);
    put(k);
    put(v);
    put(gate);
    put(retain);
    put(sigbeta);
    put(siggate);
    float* out = p;
    gdp_recurrence<<<kHeads, kRowsPerHead>>>(
        base, base + q.size(), base + q.size() + k.size(),
        base + q.size() + k.size() + v.size(),
        base + q.size() + k.size() + v.size() + gate.size(),
        base + q.size() + k.size() + v.size() + gate.size() + retain.size(),
        base + q.size() + k.size() + v.size() + gate.size() + retain.size() +
            sigbeta.size(),
        static_cast<float*>(matrix_dev), out);
    check(hipGetLastError());
    Vec result(1536);
    check(hipMemcpy(result.data(), out, 1536 * 4, hipMemcpyDeviceToHost));
    // Write the updated state back: the host stays the single authority.
    check(hipMemcpy(host_matrix, matrix_dev, kMatrixFloats * sizeof(float),
                    hipMemcpyDeviceToHost));
    return result;
  }
};
GdpCoreDevice::GdpCoreDevice() : impl(new GdpCoreDeviceImpl) {}
GdpCoreDevice::~GdpCoreDevice() {
  delete impl;
}
Vec GdpCoreDevice::run(const Vec& q, const Vec& k, const Vec& v,
                       const Vec& gate, const Vec& retain, const Vec& sigbeta,
                       const Vec& siggate, float* host_matrix) {
  return impl->run(q, k, v, gate, retain, sigbeta, siggate, host_matrix);
}
}  // namespace nano
