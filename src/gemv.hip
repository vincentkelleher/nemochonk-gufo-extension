#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/host_budget.hpp>
#include <stdexcept>
#include <string>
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
  Buffer() = default;
  explicit Buffer(size_t n) {
    if (n)
      check(hipMalloc(&p, n));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& o) noexcept : p(o.p) { o.p = nullptr; }
  Buffer& operator=(Buffer&& o) noexcept {
    if (this != &o) {
      if (p)
        (void)hipFree(p);
      p = o.p;
      o.p = nullptr;
    }
    return *this;
  }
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
// Decode one packed E2M1 nibble.
//
// This was a `const float lut[8]` indexed by a runtime value. A dynamically
// indexed local array goes to local memory, so every one of the 32 nibbles a
// thread touches paid a local-memory load; the expert GEMV measured ~163 GB/s
// against the 231 this device reaches on large shapes.
//
// The eight codes are 0, .5, 1, 1.5, 2, 3, 4, 6: a 2-bit exponent with bias 1
// and a 1-bit mantissa, so the value can be built as an exact float bit pattern
// instead. Every result is exactly representable, so this is bit-identical to
// the table it replaces, not an approximation.
__device__ __forceinline__ float e2m1(unsigned code) {
  const unsigned mag = code & 7u;
  const unsigned e = mag >> 1;  // 0..3
  const unsigned m = mag & 1u;
  // e == 0 is the subnormal range: 0 or 0.5. Otherwise 2^(e-1) * (1 + m/2).
  const unsigned bits =
      e ? (((126u + e) << 23) | (m << 22)) : (m ? 0x3F000000u : 0u);
  const float v = __uint_as_float(bits);
  return (code & 8u) ? -v : v;
}
// Materialize rounded E4M3 operands once for non-expert projections.
__global__ void scale_weights(uint16_t* w, const float* scale, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
    float s = scale[i / 32];
    float v = __uint_as_float(unsigned(w[i]) << 16);
    w[i] = uint16_t(__float_as_uint(s == 0 ? 0 : e4m3(v / s) * s) >> 16);
  }
}
// One dot product for `row`. Thread t sums elements t, t+128, ... then a tree
// reduction, so single and batched launches give bit-identical results.
template<bool expert>
__device__ void rowdot(const void* w, const uint8_t* scale, const float* x,
                       int row, int cols, float* y) {
  const int t = threadIdx.x;
  float sum = 0;
  if constexpr (expert) {
    for (int i = t; i < cols / 2; i += 128) {
      const int k = row * (cols / 2) + i;
      const unsigned q = static_cast<const uint8_t*>(w)[k];
      const float s = __uint_as_float(unsigned(scale[k / 16]) << 23);
      sum += s * (e2m1(q) * x[2 * i] + e2m1(q >> 4) * x[2 * i + 1]);
    }
  } else {
    for (int i = t; i < cols; i += 128) {
      const float val = __uint_as_float(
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
template<bool expert>
__global__ void mv(const void* w, const uint8_t* scale, const float* x,
                   float* y, int cols) {
  rowdot<expert>(w, scale, x, blockIdx.x, cols, y);
}
// Two rows per 256-thread block: threads 0..127 own row 2b, threads 128..255
// own row 2b+1. Each half runs the identical 128-thread accumulation it would
// have run alone - thread `t` still sums elements t, t+128, ... and the reduce
// tree is over the same 128 partials - so both rows are bit-identical to `mv`.
//
// The point is the activation load: both halves read the same `x` at the same
// index in the same instruction, so the read is issued once for two rows
// instead of twice. `wk` (9216x3072) and the 262144-row head were the shapes
// measurably below the 227 GB/s that `wq` reaches, and both are activation-read
// heavy.
template<bool expert>
__global__ void mv2(const void* w, const uint8_t* scale, const float* x,
                    float* y, int cols, int rows) {
  const int half = threadIdx.x >> 7;  // 0 or 1
  const int t = threadIdx.x & 127;    // position within the row's 128
  const int row = blockIdx.x * 2 + half;
  float sum = 0;
  if (row < rows) {
    if constexpr (expert) {
      for (int i = t; i < cols / 2; i += 128) {
        const int k = row * (cols / 2) + i;
        const unsigned q = static_cast<const uint8_t*>(w)[k];
        const float s = __uint_as_float(unsigned(scale[k / 16]) << 23);
        sum += s * (e2m1(q) * x[2 * i] + e2m1(q >> 4) * x[2 * i + 1]);
      }
    } else {
      for (int i = t; i < cols; i += 128) {
        const float val = __uint_as_float(
            unsigned(static_cast<const uint16_t*>(w)[row * cols + i]) << 16);
        sum += val * x[i];
      }
    }
  }
  __shared__ float partial[256];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (t < stride)
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (t == 0 && row < rows)
    y[row] = partial[half * 128];
}

// Four rows per 512-thread block, same 128-thread-per-row structure. Four
// activations per load instead of two; see `mv2` for why that is bit-identical.
template<bool expert>
__global__ void mv4(const void* w, const uint8_t* scale, const float* x,
                    float* y, int cols, int rows) {
  const int quarter = threadIdx.x >> 7;  // 0..3
  const int t = threadIdx.x & 127;
  const int row = blockIdx.x * 4 + quarter;
  float sum = 0;
  if (row < rows) {
    if constexpr (expert) {
      for (int i = t; i < cols / 2; i += 128) {
        const int k = row * (cols / 2) + i;
        const unsigned q = static_cast<const uint8_t*>(w)[k];
        const float s = __uint_as_float(unsigned(scale[k / 16]) << 23);
        sum += s * (e2m1(q) * x[2 * i] + e2m1(q >> 4) * x[2 * i + 1]);
      }
    } else {
      for (int i = t; i < cols; i += 128) {
        const float val = __uint_as_float(
            unsigned(static_cast<const uint16_t*>(w)[row * cols + i]) << 16);
        sum += val * x[i];
      }
    }
  }
  __shared__ float partial[512];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (t < stride)
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (t == 0 && row < rows)
    y[row] = partial[quarter * 128];
}

// Multi-token GEMV: one weight row read, `kTokens` output rows.
//
// Layout: `x` is [kTokens][cols] (token-major), `y` is [kTokens][rows].
// Bit-identity is preserved by construction: thread `t` still sums elements
// t, t+128, ... for each token independently, and each token's 128 partials are
// tree-reduced exactly as `mv` does. The only change is that one weight load
// serves every token in the group, instead of being re-fetched per token.
//
// The weight read is the term that matters: a dense projection at 3072 wide
// costs 6 KiB of weights per row but only 12 KiB of activations per *token*, so
// for T tokens a per-token GEMV reads T x the weights while a grouped one reads
// them once. That is what makes prompt processing quadratic in weight traffic
// today.
constexpr int kTokenGroup = 8;

template<bool expert>
__global__ void mv_tokens(const void* w, const uint8_t* scale, const float* x,
                          float* y, int cols, int rows, int tokens) {
  __shared__ float partial[128 * kTokenGroup];
  // 3072 BF16 = 6 KiB; the widest projection in this model is 3072 wide. Kept
  // as a literal because `kStageMaxCols` is declared below, after `mv_stage`.
  __shared__ uint16_t tstage[3072];
  const int t = threadIdx.x;
  float sum[kTokenGroup];
#pragma unroll
  for (int k = 0; k < kTokenGroup; k++)
    sum[k] = 0.f;
  const int row = blockIdx.x;
  if (row < rows) {
    if constexpr (expert) {
      for (int i = t; i < cols / 2; i += 128) {
        const int k = row * (cols / 2) + i;
        const unsigned q = static_cast<const uint8_t*>(w)[k];
        const float s = __uint_as_float(unsigned(scale[k / 16]) << 23);
        const float w0 = s * e2m1(q);
        const float w1 = s * e2m1(q >> 4);
#pragma unroll
        for (int j = 0; j < kTokenGroup; j++) {
          if (j < tokens) {
            const float* xj = x + size_t(j) * cols;
            sum[j] += w0 * xj[2 * i] + w1 * xj[2 * i + 1];
          }
        }
      }
    } else {
      // Stage this row into LDS with 128-bit loads, then sum with the original
      // stride. `mv_tokens` is the prefill path and shares the dense GEMV's
      // shape, so it gets the same treatment as `mv_stage`: same arithmetic,
      // wider fetch, bit-identical for the same reason.
      const auto* src = reinterpret_cast<const uint4*>(
          static_cast<const uint16_t*>(w) + size_t(row) * cols);
      auto* dst = reinterpret_cast<uint4*>(tstage);
      const int groups = cols / 8;
      for (int g = t; g < groups; g += 128)
        dst[g] = src[g];
      __syncthreads();
      for (int i = t; i < cols; i += 128) {
        const float val = __uint_as_float(unsigned(tstage[i]) << 16);
#pragma unroll
        for (int j = 0; j < kTokenGroup; j++)
          if (j < tokens)
            sum[j] += val * x[size_t(j) * cols + i];
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kTokenGroup; j++)
    partial[j * 128 + t] = sum[j];
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (t < stride) {
#pragma unroll
      for (int j = 0; j < kTokenGroup; j++)
        if (j < tokens)
          partial[j * 128 + t] += partial[j * 128 + t + stride];
    }
    __syncthreads();
  }
  if (t == 0 && row < rows) {
#pragma unroll
    for (int j = 0; j < kTokenGroup; j++)
      if (j < tokens)
        y[size_t(j) * rows + row] = partial[j * 128];
  }
}
// Dense GEMV with vectorised weight fetch and an unchanged reduction.
//
// `rowdot<false>` reads one BF16 per instruction, which is why the dense
// projections sit at ~174 GB/s while the device reaches 227 on wide shapes. The
// obvious fix - have each thread own a contiguous run of 8 and load 16 bytes -
// changes which lane owns which element, hence the summation order, and
// measured 5.3e-2 relative RMS against the reference: divergence, not
// reassociation.
//
// This variant keeps the original arithmetic exactly and only changes where the
// bytes come from. The block stages `kStageRows` rows of BF16 into shared
// memory with `uint4` loads (8 elements per instruction), then thread `t` sums
// elements t, t+128, ... of its row from LDS in that same sequence, and the 128
// partials are tree-reduced as before. Every product is formed and accumulated
// in the original order, so the result is bit-identical to `mv4`; the win is
// that the global fetch is 8x wider.
constexpr int kStageRows = 4;
// 4096 BF16 per row; the widest dense projection in this model has
// cols = 4096 (shared_experts.w2 and sparse wo, both 3072 x 4096), so
// kStageRows rows need 32 KiB of LDS against the 64 KiB gfx1151 provides.
constexpr int kStageMaxCols = 4096;

__global__ void mv_stage(const void* w, const float* x, float* y, int cols,
                         int rows) {
  __shared__ uint16_t stage[kStageRows * kStageMaxCols];
  // `acc` is per (quarter, thread); declared once so the barrier below is not
  // inside a divergent branch.
  __shared__ float partial[kStageRows][128];
  const int quarter = threadIdx.x >> 7;
  const int t = threadIdx.x & 127;
  const int first = blockIdx.x * kStageRows;
  const int mine = first + quarter;
  // Cooperative staging: all threads help copy every row, 8 BF16 per load.
  for (int r = 0; r < kStageRows; r++) {
    const int row = first + r;
    if (row >= rows)
      break;
    const auto* src = reinterpret_cast<const uint4*>(
        static_cast<const uint16_t*>(w) + size_t(row) * cols);
    auto* dst = reinterpret_cast<uint4*>(stage + r * kStageMaxCols);
    const int groups = cols / 8;
    for (int g = threadIdx.x; g < groups; g += blockDim.x)
      dst[g] = src[g];
  }
  __syncthreads();
  float sum = 0;
  if (mine < rows) {
    const uint16_t* row = stage + quarter * kStageMaxCols;
    for (int i = t; i < cols; i += 128)
      sum += __uint_as_float(unsigned(row[i]) << 16) * x[i];
  }
  partial[quarter][t] = sum;
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (t < stride)
      partial[quarter][t] += partial[quarter][t + stride];
    __syncthreads();
  }
  if (t == 0 && mine < rows)
    y[mine] = partial[quarter][0];
}
constexpr int latent = 768, hidden = 4096, ranks = 10;
constexpr size_t matrix_bytes = hidden * latent / 2;
struct PackedRanks {
  const uint8_t* w[ranks];
};
template<bool first>
__global__ void routed_mv(PackedRanks matrices, const float* x, float* y) {
  constexpr int rows = first ? hidden : latent;
  constexpr int cols = first ? latent : hidden;
  const unsigned rank = blockIdx.y;
  const auto* w = matrices.w[rank];
  rowdot<true>(w, w + matrix_bytes, x + (first ? 0 : rank * cols), blockIdx.x,
               cols, y + rank * rows);
}
// The same dot product with the row staged through exactly-sized shared
// memory. `rowdot<true>` reads one packed byte per element per thread from
// global, and the audit measured that byte-granular stream capping ~59-61
// GB/s where wide reads of the same pool reach 237 GB/s — the load pattern,
// not the arithmetic, is the constraint. Staging converts the global stream
// to uint4-wide loads, then each thread runs the UNCHANGED strided loop
// against LDS: same bytes, same order, same decode, same reduction, so the
// output is bit-identical by construction.
//
// The earlier `routed_mv_stage` attempt (rejected 4x slower) sized its LDS
// buffer for the widest row for every block, wasting most of the shared
// budget on 768-wide rows and collapsing occupancy. Here `cols` is a
// template constant, so the buffer is exactly `cols/2` bytes: 384 B for the
// up-pass, 2048 B for the down-pass, and every block stages the same
// footprint it consumes. Cold A/B at the engine's shape (28 layers x 10
// ranks, bit-identity asserted every run):
//   W1 7.93 -> 6.51 ms (-18%)   W2 7.66 -> 3.91 ms (-49%)
template<bool first>
__global__ void routed_mv_staged(PackedRanks matrices, const float* x,
                                 float* y) {
  constexpr int rows = first ? hidden : latent;
  constexpr int cols = first ? latent : hidden;
  constexpr int data_bytes = cols / 2;
  static_assert(data_bytes % 16 == 0, "packed row not 16-byte aligned");
  __shared__ uint8_t stage[data_bytes];
  __shared__ float partial[128];
  const unsigned rank = blockIdx.y;
  const int row = blockIdx.x;
  const uint8_t* w = matrices.w[rank];
  const uint4* src =
      reinterpret_cast<const uint4*>(w + size_t(row) * data_bytes);
  uint4* dst = reinterpret_cast<uint4*>(stage);
  constexpr int groups = data_bytes / 16;
  const int t = threadIdx.x;
  for (int g = t; g < groups; g += 128)
    dst[g] = src[g];
  __syncthreads();
  const float* xin = x + (first ? 0 : rank * cols);
  float* yout = y + rank * rows;
  const uint8_t* scale = w + matrix_bytes;
  float sum = 0;
  for (int i = t; i < cols / 2; i += 128) {
    const int k = row * (cols / 2) + i;
    const unsigned q = stage[i];
    const float s = __uint_as_float(unsigned(scale[k / 16]) << 23);
    sum += s * (e2m1(q) * xin[2 * i] + e2m1(q >> 4) * xin[2 * i + 1]);
  }
  partial[t] = sum;
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (t < stride)
      partial[t] += partial[t + stride];
    __syncthreads();
  }
  if (t == 0)
    yout[row] = partial[0];
}
__global__ void routed_activation(float* h, const float* table) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned u = __float_as_uint(fmaxf(h[i], 0.f));
  const unsigned index = ((u + 32767 + ((u >> 16) & 1)) >> 16) & 0x7fff;
  // Clamped squared ReLU is monotone. All lanes in a group must use the
  // scale associated with its largest rounded pre-activation, including zero.
  unsigned top = index;
  for (int step = 16; step; step /= 2)
    top = max(top, __shfl_xor(top, step, 32));
  const float scale = table[32768 + top];
  h[i] = e4m3(table[index] / scale) * scale;
}
// Sparse attention over the selected rows, on the device.
//
// The host path does, per layer and per token: 16 heads x 2048 selected keys,
// scoring each against a 256-wide query, softmax, then a rank-1 accumulate into
// a 256-wide output. That is 33.6 MFLOP done as three scalar passes over a
// dequantised float buffer, and it measured 6-36 GFLOP/s depending only on the
// compiler flags -- the GPU sat idle.
//
// One block per head: 256 threads, one thread per output column. Thread j keeps
// out[j] in a register, walks all 2048 keys, and needs the softmax weights,
// which the whole block computes cooperatively and keeps in shared memory.
// Reduction order matches the host path: dot products sum k = 0..255 in order,
// softmax normalises the same way, and out[j] accumulates over i in order.
//
// `keys` and `values` are the row-major [n][256] buffers the gather step
// builds.
constexpr int kAttnThreads = 256;
__global__ void sparseAttention(const float* q, const float* keys,
                                const float* values, int n, float* out) {
  __shared__ float weights[2048];
  __shared__ float reduce[kAttnThreads];
  const int head = blockIdx.x;
  const int t = threadIdx.x;
  const float* qh = q + head * 256;
  // Scores: one dot per key, spread across the block.
  for (int i = t; i < n; i += kAttnThreads) {
    const float* k = keys + size_t(i) * 256;
    float s = 0;
    for (int j = 0; j < 256; j++)
      s += qh[j] * k[j];
    weights[i] = s / 16.f;
  }
  __syncthreads();
  // Max is order-independent, so any reduction is fine.
  float m = -INFINITY;
  for (int i = t; i < n; i += kAttnThreads)
    m = fmaxf(m, weights[i]);
  reduce[t] = m;
  __syncthreads();
  for (int stride = kAttnThreads / 2; stride > 0; stride /= 2) {
    if (t < stride)
      reduce[t] = fmaxf(reduce[t], reduce[t + stride]);
    __syncthreads();
  }
  m = reduce[0];
  __syncthreads();
  for (int i = t; i < n; i += kAttnThreads)
    weights[i] = expf(weights[i] - m);
  __syncthreads();
  // The normaliser must match the host bit for bit. The host sums
  // exp(s_i - m) sequentially over i = 0..n-1, and a tree reduction sums in a
  // different association order (measured 1.4e-3 divergence). One thread walks
  // the shared array in the host's own order; n <= 2048 adds, which is far
  // cheaper than the value pass below.
  if (t == 0) {
    float seq = 0;
    for (int i = 0; i < n; i++)
      seq += weights[i];
    reduce[0] = seq;
  }
  __syncthreads();
  const float norm = reduce[0];
  // The GPU and the host compute exp differently (device expf vs libm exp), so
  // this kernel is NOT bit-identical to the host path: measured 1.4e-3 worst
  // relative at 2048 keys, driven entirely by the exponential rather than by
  // reduction order (a sequential normaliser changed nothing). It is within
  // the tolerance the parity test enforces, and the drift is the same class as
  // any float reassociation -- but it is a real numerical change, not free
  // transport, so enabling it is a fidelity decision.
  float acc = 0;
  for (int i = 0; i < n; i++)
    acc += weights[i] * values[size_t(i) * 256 + t];
  out[head * 256 + t] = acc / norm;
}
// Quantized-row attention: takes the rows as the cache stores them and
// dequantizes on the device.
//
// The host gather builds two 2048 x 256 float buffers per layer per token
// (4 MiB) by calling the per-element dequantizer, then ships them. Instead this
// ships the 5x128 codes and 5 scales of each selected row (648 bytes) and
// expands them here. Traffic per layer drops from 4 MiB of floats to ~1.3 MiB
// of codes, and the host stops doing 1M table lookups per layer.
//
// Layout: `rows` is n * sizeof(Kv) bytes, viewable because Kv is trivially
// copyable. `values` are parts 2 and 3, keys are parts 0 and 1, the same
// mapping get() uses.
struct GpuKv {
  uint8_t data[5][128];
  float scale[5];
};
static_assert(sizeof(GpuKv) == 128 * 5 + 4 * 5, "Kv layout changed");
__device__ inline float decode_kv(uint8_t c) {
  // The cache's own codec, mirroring Engine's value(): a sign bit plus a 4-bit
  // offset exponent and a 3-bit mantissa. This is NOT E2M1 -- using the E2M1
  // table here produced garbage (1.2e5 relative error) before it was corrected.
  //
  // ldexpf is not bit-identical to the host's std::ldexp (measured 7.6e-6
  // divergence on scores), so build the power of two directly as a bit pattern
  // and multiply: 2^e for integer e is exact in both, and a float multiply is
  // the same operation on both sides.
  const int e = (c >> 3) & 15;
  const int shift = max(1, e) - 10;
  const int exponent = shift < -126 ? -126 : shift;
  const float pow2 = __uint_as_float(unsigned(exponent + 127) << 23);
  const float mant = float((c & 7) + (e ? 8 : 0));
  return (c & 128 ? -1.f : 1.f) * (mant * pow2);
}
// One block per head, 256 threads, one output column per thread.
__global__ void sparseAttentionQuantized(const float* q, const GpuKv* rows,
                                         const int* ids, int n, float* out) {
  __shared__ float scores[2048];
  __shared__ float reduce[kAttnThreads];
  const int head = blockIdx.x;
  const int t = threadIdx.x;
  const float* qh = q + head * 256;
  // Score pass: thread strides over keys; each dot walks the 256 codes of the
  // shared K head, dequantizing as it goes.
  for (int i = t; i < n; i += kAttnThreads) {
    const GpuKv& r = rows[ids[i]];
    float s = 0;
    // parts 0 and 1 hold the two 128-wide halves of the key.
    for (int j = 0; j < 256; j++) {
      const int part = j / 128, off = j % 128;
      s += qh[j] * (r.scale[part] * decode_kv(r.data[part][off]));
    }
    scores[i] = s / 16.f;
  }
  __syncthreads();
  float m = -INFINITY;
  for (int i = t; i < n; i += kAttnThreads)
    m = fmaxf(m, scores[i]);
  reduce[t] = m;
  __syncthreads();
  for (int stride = kAttnThreads / 2; stride > 0; stride /= 2) {
    if (t < stride)
      reduce[t] = fmaxf(reduce[t], reduce[t + stride]);
    __syncthreads();
  }
  m = reduce[0];
  __syncthreads();
  for (int i = t; i < n; i += kAttnThreads)
    scores[i] = expf(scores[i] - m);
  __syncthreads();
  if (t == 0) {
    float seq = 0;
    for (int i = 0; i < n; i++)
      seq += scores[i];
    reduce[0] = seq;
  }
  __syncthreads();
  const float norm = reduce[0];
  // Value pass: this thread owns one output column j and walks keys in order.
  const int part = 2 + t / 128, off = t % 128;
  float acc = 0;
  for (int i = 0; i < n; i++) {
    const GpuKv& r = rows[ids[i]];
    acc += scores[i] * (r.scale[part] * decode_kv(r.data[part][off]));
  }
  out[head * 256 + t] = acc / norm;
}
// Indexer scoring on the device.
//
// The host path walks every historical row once per sparse layer per token,
// dequantizing its 128 index-key codes and accumulating four head scores. At
// 8191 tokens that is 8192 rows x 128 lookups x 8 layers per token, and it
// measured 4.07 ms per layer -- the last host-bound piece of the sparse path.
//
// One thread per candidate: the row's codes are already the input, so the
// thread decodes each of the 128 values once and applies all four head weights.
// The caller then ranks the scores on the host (a top-2048 over pos+1 floats,
// which is cheap next to the scan).
__global__ void indexerScores(const float* iq, const float* wt,
                              const GpuKv* rows, int n, float* scores) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const GpuKv& r = rows[i];
  const uint8_t* code = r.data[4];
  const float scale = r.scale[4];
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (int j = 0; j < 128; j++) {
    // Same order as the host: scale multiplies the element before the dot.
    const float v = scale * decode_kv(code[j]);
    a0 += v * iq[j];
    a1 += v * iq[128 + j];
    a2 += v * iq[256 + j];
    a3 += v * iq[384 + j];
  }
  scores[i] = wt[0] * fmaxf(0.f, a0) + wt[1] * fmaxf(0.f, a1) +
              wt[2] * fmaxf(0.f, a2) + wt[3] * fmaxf(0.f, a3);
}
// Fused batch: blockIdx.x selects a (job, row) pair through a prefix-sum table,
// so one launch covers every projection of an engine phase. Each job's inputs
// are already staged in one device buffer.
__global__ void mvBatch(const void* const* ws, const uint8_t* const* scales,
                        const float* const* xs, float* const* ys,
                        const int* cols, const int* offs, const int* experts,
                        int jobs) {
  int job = 0;
  while (job + 1 < jobs && blockIdx.x >= offs[job + 1])
    job++;
  const int row = blockIdx.x - offs[job];
  if (experts[job])
    rowdot<true>(ws[job], scales[job], xs[job], row, cols[job], ys[job]);
  else
    rowdot<false>(ws[job], scales[job], xs[job], row, cols[job], ys[job]);
}
}  // namespace
struct Device::Storage {
  DeviceCounters counters;
  static constexpr size_t input_floats = 12288, output_floats = 262144;
  static_assert(latent * ranks <= input_floats &&
                hidden * ranks <= output_floats);
  Buffer x{input_floats * sizeof(float)}, y{output_floats * sizeof(float)},
      scales{12288 * 96 * sizeof(float)};
  std::unordered_map<const void*, Buffer> dense;
  size_t bytes = 0;
  // Packed expert weights live in a slab of fixed-size slots. A slot holds the
  // matrix and its E8M0 scale plane back to back; misses evict the
  // least-recently-used slot and reuse its bytes, so a full slab costs no
  // hipMalloc/hipFree. Keys are the checkpoint pointers, which are stable for
  // the device lifetime.
  // Pinned staging ring for weight uploads. Pageable copies from a file mapping
  // measured 25.7 GiB/s on this box; the same bytes from pinned host memory
  // reach 84.8 GiB/s (3.3x, tests/h2dprobe). Expert first-touch is the largest
  // single cost in a token, so the copy mechanism matters more than the kernel.
  // A bounded ring is used rather than pinning the 47 GiB working set, which on
  // UMA would be a second copy of the model.
  void* stage_pin = nullptr;
  size_t stage_pin_bytes = 0;
  static constexpr size_t kStageBytes = 8ULL << 20;  // one expert pair fits
  bool ensure_pin() {
    if (stage_pin)
      return true;
    if (hipHostMalloc(&stage_pin, kStageBytes, hipHostMallocDefault) !=
        hipSuccess) {
      stage_pin = nullptr;
      return false;  // fall back to pageable, never fail the load
    }
    stage_pin_bytes = kStageBytes;
    return true;
  }
  // Copy `n` bytes from host `src` into device `dst` through pinned staging
  // when it is available and the chunk fits; otherwise plain pageable memcpy.
  void upload_weight(void* dst, const void* src, size_t n) {
    if (n <= stage_pin_bytes && ensure_pin()) {
      std::memcpy(stage_pin, src, n);
      check(hipMemcpy(dst, stage_pin, n, hipMemcpyHostToDevice));
      return;
    }
    check(hipMemcpy(dst, src, n, hipMemcpyHostToDevice));
  }
  ~Storage() {
    if (stage_pin)
      (void)hipHostFree(stage_pin);
  }
  Buffer attn_q, attn_k, attn_v, attn_o;
  size_t attn_q_n = 0, attn_k_n = 0, attn_v_n = 0, attn_o_n = 0;
  static Buffer& alloc_scratch(Buffer& buf, size_t& have, size_t need_floats) {
    if (!buf.p || have < need_floats) {
      buf = Buffer(need_floats * sizeof(float));
      have = need_floats;
    }
    return buf;
  }
  bool vector_gemv = false;
  Buffer slab, routed_lut;
  // Token-group staging for `dense_tokens`.
  Buffer tok_in, tok_out;
  size_t tok_in_n = 0, tok_out_n = 0;
  size_t slab_capacity = 0;  // bytes the pool can ever hold
  size_t slot_bytes = 0;  // footprint of one slot, fixed by the first request
  size_t slot_count = 0;
  size_t resident_slots = 0;
  size_t slab_used = 0;  // resident_slots * slot_bytes
  // Intrusive least-recently-used list over slot indices: -1 ends the list.
  // O(1) touch and eviction even with tens of thousands of slots.
  static constexpr size_t nil = size_t(-1);
  size_t lru_head = nil, lru_tail = nil;
  // Set for the duration of a call whose live-set cannot fit the pool; forces
  // per-call staging so no returned pointer can be recycled mid-call.
  bool pool_banned = false;
  std::vector<const void*> slot_key;  // slot -> key, nullptr when unused
  std::vector<size_t> lru_prev, lru_next;
  std::vector<char> lru_linked;
  std::unordered_map<const void*, size_t> experts;
  // Device-resident copy of a session's per-layer KV history table. Both sparse
  // kernels (indexer scan, quantized attention) read the same `history` rows,
  // and in steady decode only one row per layer per token is new, yet each
  // call re-uploaded the whole table: 2 x history x 660 B per layer per token
  // — 21.17 of 26.34 MiB/token H2D at depth 2100 (BANDWIDTH-AUDIT.md).
  // Keyed by the host staging pointer (unique per session per layer) and an
  // epoch the session bumps on restore/rewind; a hit appends only
  // [cached, history) and both kernels then share one device copy.
  // Bounded: one entry per live session-layer, each at most
  // maxctx * 660 B = 5.2 MiB; a session restore re-uploads in full once.
  struct HistoryEntry {
    Buffer buf;
    size_t cached = 0;
    uint64_t epoch = 0;
  };
  std::unordered_map<const void*, HistoryEntry> history;
  // Return a device buffer holding [0, history) rows of the caller's staging
  // table, uploading only what is not already resident. `epoch` lets a
  // session invalidate its entry after a rewind/restore without touching
  // other sessions: a mismatched epoch forces a full re-upload.
  Buffer& resolve_history(const void* key, size_t history, uint64_t epoch) {
    // `GpuKv` mirrors the host `Kv` byte for byte (static_assert at its
    // definition); the table is uploaded as raw bytes either way.
    constexpr size_t kRowsMax = 8192;  // engine context cap
    auto& e = this->history[key];
    if (e.epoch != epoch || e.cached > history) {
      e.cached = 0;
      e.epoch = epoch;
    }
    if (e.cached == history)
      return e.buf;
    size_t uploaded = 0;
    if (e.cached == 0) {
      // First sight: size for the whole session so the device pointer is
      // stable for its lifetime, then upload the visible prefix.
      const size_t rows_cap = history > kRowsMax ? history : kRowsMax;
      e.buf = Buffer(rows_cap * sizeof(GpuKv));
      check(hipMemcpy(e.buf.p, key, history * sizeof(GpuKv),
                      hipMemcpyHostToDevice));
      uploaded = history;
    } else {
      // Steady decode: only the appended rows travel.
      check(hipMemcpy(
          static_cast<std::byte*>(e.buf.p) + e.cached * sizeof(GpuKv),
          static_cast<const std::byte*>(key) + e.cached * sizeof(GpuKv),
          (history - e.cached) * sizeof(GpuKv), hipMemcpyHostToDevice));
      uploaded = history - e.cached;
    }
    e.cached = history;
    counters.h2d_calls += 1;
    counters.h2d_bytes += uploaded * sizeof(GpuKv);
    return e.buf;
  }
  // Cached batched-GEMV descriptors. GDP (6 jobs), sparse wq/wk/wv (3) and the
  // MoE gate/down pair (2) issue the identical job list every token: same
  // weight pointers, same shapes, same shared activation. Rebuilding the
  // seven per-job metadata tables and re-uploading the same activation once
  // per job cost 188 redundant activation copies and 420 table uploads per
  // token (BANDWIDTH-AUDIT.md); with the tables built once the same `mvBatch`
  // kernel measured 24.92 -> 22.23 ms (GDP) and 4.03 -> 2.34 ms (gate/down)
  // with bit-identical outputs.
  struct GemvCache {
    std::vector<GemvJob> jobs;  // signature: pointers and shapes must match
    Buffer tab_w, tab_s, tab_x, tab_y, tab_cols, tab_offs, tab_exp;
    const void* in_p = nullptr;  // pooled buffers must not have moved
    const void* out_p = nullptr;
    size_t in_cap = 0, out_cap = 0, total_rows = 0, cols = 0;
  };
  std::vector<GemvCache> gemv_cache;

  static constexpr size_t align_slot = 256;
  static size_t round_slot(size_t n) {
    return (n + align_slot - 1) / align_slot * align_slot;
  }
  void lru_unlink(size_t s) {
    if (!lru_linked[s])
      return;
    const size_t p = lru_prev[s], n = lru_next[s];
    if (p == nil)
      lru_head = n;
    else
      lru_next[p] = n;
    if (n == nil)
      lru_tail = p;
    else
      lru_prev[n] = p;
    lru_prev[s] = lru_next[s] = nil;
    lru_linked[s] = 0;
  }
  void lru_append(size_t s) {
    lru_prev[s] = lru_tail;
    lru_next[s] = nil;
    if (lru_tail == nil)
      lru_head = s;
    else
      lru_next[lru_tail] = s;
    lru_tail = s;
    lru_linked[s] = 1;
  }
  void lru_touch(size_t s) {
    if (lru_linked[s] && lru_tail == s)
      return;
    lru_unlink(s);
    lru_append(s);
  }
  std::byte* slot_data(size_t i) const {
    return static_cast<std::byte*>(slab.p) + i * slot_bytes;
  }
  // Reserve `n` distinct slots before staging anything that must stay live
  // simultaneously. An LRU pool is correct for one-at-a-time use but wrong for
  // a caller holding many pointers at once: without this, each staging evicts
  // the previous slot and every pointer ends up aliasing the newest matrix.
  // Returns false when the pool cannot hold that many, so the caller can fall
  // back instead of silently aliasing.
  bool reserve_slots(size_t n) {
    if (!slab.p || !slot_count || n > slot_count)
      return false;
    while (resident_slots < n) {
      const size_t slot = resident_slots++;
      slab_used = resident_slots * slot_bytes;
      (void)slot;
    }
    return true;
  }
  // Pooled batch scratch: grown once, then reused, so a phase costs no
  // allocation. Sizes are in elements.
  Buffer p_in, p_out, p_w, p_s, p_x, p_y, p_cols, p_offs, p_exp;
  // One capacity per buffer. These shared a single `p_ptr_n` counter, so the
  // first table's allocation satisfied every check and the other four were
  // never allocated at all - passing null pointer tables to `mvBatch`, which
  // the device rejects with a sticky `invalid argument` that then poisons the
  // next launch too.
  size_t p_in_n = 0, p_out_n = 0;
  size_t p_w_n = 0, p_s_n = 0, p_x_n = 0, p_y_n = 0, p_exp_n = 0;
  void ensure(Buffer& buf, size_t& have, size_t need, size_t elem) {
    if (have >= need)
      return;
    size_t cap = std::max(need, have ? have * 2 : need);
    buf = Buffer(cap * elem);
    have = cap;
  }

  template<bool expert>
  Vec run(const void* w, const uint8_t* scale, size_t rows, const Vec& v) {
    if (v.size() > 12288 || rows > 262144 || rows == 0)
      throw std::invalid_argument("invalid projection");
    // Every projection is a full synchronous round trip: upload the activation,
    // launch, wait for the result. Counting them is the only way to price the
    // intercept, and this counter was never incremented before.
    x.upload(v.data(), v.size() * 4);
    counters.h2d_calls += 1;
    counters.h2d_bytes += v.size() * 4;
    counters.launches += 1;
    const int cols = int(v.size());
    if (vector_gemv && !expert && cols <= kStageMaxCols && cols % 8 == 0 &&
        rows >= kStageRows) {
      // Wide fetch, unchanged reduction: bit-identical by construction.
      mv_stage<<<unsigned((rows + kStageRows - 1) / kStageRows),
                 kStageRows * 128>>>(w, static_cast<const float*>(x.p),
                                     static_cast<float*>(y.p), cols, int(rows));
    } else if (rows >= 4) {
      mv4<expert><<<unsigned((rows + 3) / 4), 512>>>(
          w, scale, static_cast<float*>(x.p), static_cast<float*>(y.p), cols,
          int(rows));
    } else if (rows >= 2) {
      mv2<expert><<<unsigned((rows + 1) / 2), 256>>>(
          w, scale, static_cast<float*>(x.p), static_cast<float*>(y.p), cols,
          int(rows));
    } else {
      mv<expert><<<unsigned(rows), 128>>>(w, scale, static_cast<float*>(x.p),
                                          static_cast<float*>(y.p), cols);
    }
    check(hipGetLastError());
    Vec out(rows);
    check(hipMemcpy(out.data(), y.p, rows * 4, hipMemcpyDeviceToHost));
    counters.d2h_calls += 1;
    counters.d2h_bytes += rows * 4;
    return out;
  }
  // Returns the device address of an expert's packed matrix, whose E8M0 scale
  // plane follows at +data_bytes.
  //
  // The slab is a permanent store, not a cache. Every packed matrix in the
  // checkpoint has the same footprint (4096x768 packed 4-bit plus its scale
  // plane), and 28,672 of them occupy 47.9 GB of the 50.9 GB the working set
  // needs, so they are placed once in first-touch order and never move. An
  // earlier version ran an LRU over 30,464 slots; because the slot count is
  // close to the matrix count, a token's touch order evicted experts it needed
  // again a few layers later, and it re-uploaded ~400 MiB per token while the
  // slab was far from full.
  //
  // Placement is ordinal, so a resident matrix costs one hash lookup and no
  // data movement, and a miss is a first touch that appends. The bounded-slab
  // fallbacks below stay for small or contended hosts: with fewer slots than
  // matrices the ordinal store is abandoned for per-call staging rather than
  // silently aliasing.
  const void* stage_expert(const void* w, const void* scale, size_t data_bytes,
                           std::vector<Buffer>& keep) {
    const size_t need = data_bytes + data_bytes / 16;
    if (!slab.p || need > slab_capacity || pool_banned) {
      // No slab, or this expert alone exceeds it: copy per call and say so.
      keep.emplace_back(need);
      upload_weight(keep.back().p, w, data_bytes);
      upload_weight(static_cast<std::byte*>(keep.back().p) + data_bytes, scale,
                    data_bytes / 16);
      counters.h2d_calls += 2;
      counters.h2d_bytes += need;
      counters.expert_mallocs += 1;
      return keep.back().p;
    }
    if (!slot_bytes) {
      slot_bytes = round_slot(need);
      slot_count = std::max<size_t>(slab_capacity / slot_bytes, 1);
      slot_key.assign(slot_count, nullptr);
      lru_prev.assign(slot_count, nil);
      lru_next.assign(slot_count, nil);
      lru_linked.assign(slot_count, 0);
    }
    if (need > slot_bytes) {
      // A wider matrix than the pool was sized for: stream it, do not resize.
      keep.emplace_back(need);
      upload_weight(keep.back().p, w, data_bytes);
      upload_weight(static_cast<std::byte*>(keep.back().p) + data_bytes, scale,
                    data_bytes / 16);
      counters.h2d_calls += 2;
      counters.h2d_bytes += need;
      counters.expert_mallocs += 1;
      return keep.back().p;
    }
    if (auto it = experts.find(w); it != experts.end()) {
      lru_touch(it->second);
      return slot_data(it->second);
    }
    if (resident_slots >= slot_count) {
      // Every slot is taken, so this matrix cannot be stored permanently. Say
      // so honestly and stage per call rather than evicting a matrix a later
      // layer will need again: a 30,464-slot LRU against 28,672 matrices in
      // touch order was evicting more than it served.
      keep.emplace_back(need);
      upload_weight(keep.back().p, w, data_bytes);
      upload_weight(static_cast<std::byte*>(keep.back().p) + data_bytes, scale,
                    data_bytes / 16);
      counters.h2d_calls += 2;
      counters.h2d_bytes += need;
      counters.expert_mallocs += 1;
      return keep.back().p;
    }
    const size_t slot = resident_slots++;
    slab_used = resident_slots * slot_bytes;
    auto* base = slot_data(slot);
    // Data and scale are contiguous in some checkpoints (the scale plane
    // follows the matrix). Verify, and use one copy when it holds.
    const bool contiguous = static_cast<const std::byte*>(scale) ==
                            static_cast<const std::byte*>(w) + data_bytes;
    if (contiguous) {
      upload_weight(base, w, need);
      counters.h2d_calls += 1;
    } else {
      upload_weight(base, w, data_bytes);
      upload_weight(base + data_bytes, scale, need - data_bytes);
      counters.h2d_calls += 2;
    }
    counters.h2d_bytes += need;
    slot_key[slot] = w;
    lru_touch(slot);
    experts.emplace(w, slot);
    return base;
  }
};
Vec Device::attention(const Vec& q, const Vec& keys, const Vec& values,
                      size_t n) const {
  if (n == 0 || n > 2048 || q.size() != 16 * 256 || keys.size() != n * 256 ||
      values.size() != n * 256)
    throw std::invalid_argument("invalid attention shape");
  auto& b = *buffers;
  Vec out(16 * 256);
  // Pooled: the same buffers serve every layer and token, so a steady-state
  // decode loop performs no allocation here.
  auto& qb = b.alloc_scratch(b.attn_q, b.attn_q_n, q.size());
  auto& kb = b.alloc_scratch(b.attn_k, b.attn_k_n, keys.size());
  auto& vb = b.alloc_scratch(b.attn_v, b.attn_v_n, values.size());
  auto& ob = b.alloc_scratch(b.attn_o, b.attn_o_n, out.size());
  if (!qb.p || !kb.p || !vb.p || !ob.p)
    return {};
  qb.upload(q.data(), q.size() * sizeof(float));
  kb.upload(keys.data(), keys.size() * sizeof(float));
  vb.upload(values.data(), values.size() * sizeof(float));
  sparseAttention<<<16, kAttnThreads>>>(
      static_cast<const float*>(qb.p), static_cast<const float*>(kb.p),
      static_cast<const float*>(vb.p), int(n), static_cast<float*>(ob.p));
  if (hipGetLastError() != hipSuccess)
    return {};
  check(hipMemcpy(out.data(), ob.p, out.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
  return out;
}
Vec Device::attention_quantized(const Vec& q, const void* rows, size_t history,
                                const int* ids, size_t n,
                                uint64_t epoch) const {
  if (n == 0 || n > 2048 || q.size() != 16 * 256 || !rows || !ids ||
      history == 0 || history > (size_t(1) << 20))
    throw std::invalid_argument("invalid quantized attention shape");
  for (size_t i = 0; i < n; i++)
    if (ids[i] < 0 || size_t(ids[i]) >= history)
      throw std::invalid_argument("attention id out of range");
  auto& b = *buffers;
  Vec out(16 * 256);
  // Both sparse kernels share one device-resident history copy; only the
  // appended rows are uploaded per call (see Storage::history).
  auto& rb = b.resolve_history(rows, history, epoch);
  auto& qb = Storage::alloc_scratch(b.attn_q, b.attn_q_n, q.size());
  auto& ob = Storage::alloc_scratch(b.attn_o, b.attn_o_n, out.size());
  static thread_local Buffer idbuf;
  static thread_local size_t idbuf_n = 0;
  if (idbuf_n < n) {
    idbuf = Buffer(2048 * sizeof(int));
    idbuf_n = 2048;
  }
  if (!rb.p || !qb.p || !ob.p || !idbuf.p)
    return {};
  qb.upload(q.data(), q.size() * sizeof(float));
  check(hipMemcpy(idbuf.p, ids, n * sizeof(int), hipMemcpyHostToDevice));
  sparseAttentionQuantized<<<16, kAttnThreads>>>(
      static_cast<const float*>(qb.p), static_cast<const GpuKv*>(rb.p),
      static_cast<const int*>(idbuf.p), int(n), static_cast<float*>(ob.p));
  if (hipGetLastError() != hipSuccess)
    return {};
  check(hipMemcpy(out.data(), ob.p, out.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
  return out;
}
Vec Device::indexer_scores(const Vec& iq, const Vec& wt, const void* rows,
                           size_t history, uint64_t epoch) const {
  if (iq.size() != 512 || wt.size() != 4 || !rows || history == 0 ||
      history > (size_t(1) << 20))
    throw std::invalid_argument("invalid indexer shape");
  auto& b = *buffers;
  // Shares the device-resident history copy with quantized attention.
  auto& rb = b.resolve_history(rows, history, epoch);
  auto& qb = Storage::alloc_scratch(b.attn_q, b.attn_q_n, iq.size());
  auto& wb = Storage::alloc_scratch(b.attn_v, b.attn_v_n, wt.size());
  auto& sb = Storage::alloc_scratch(b.attn_o, b.attn_o_n, history);
  if (!rb.p || !qb.p || !wb.p || !sb.p)
    return {};
  qb.upload(iq.data(), iq.size() * sizeof(float));
  wb.upload(wt.data(), wt.size() * sizeof(float));
  const int threads = 256;
  const int blocks = int((history + threads - 1) / threads);
  indexerScores<<<blocks, threads>>>(
      static_cast<const float*>(qb.p), static_cast<const float*>(wb.p),
      static_cast<const GpuKv*>(rb.p), int(history), static_cast<float*>(sb.p));
  if (hipGetLastError() != hipSuccess)
    return {};
  Vec out(history);
  check(hipMemcpy(out.data(), sb.p, history * sizeof(float),
                  hipMemcpyDeviceToHost));
  return out;
}
Vec Device::routed(const ExpertPairs& weights, const Vec& x) {
  static_assert(ExpertPairs{}.size() == ranks);
  if (x.size() != latent)
    throw std::invalid_argument("invalid routed activation");
  for (auto& pair : weights)
    if (!pair.w1 || !pair.w2 || !pair.s1 || !pair.s2)
      throw std::invalid_argument("missing routed matrix");
  auto& b = *buffers;
  if (!b.routed_lut.p) {
    auto table = routed_tables();
    Buffer lut(table.size() * sizeof(float));
    lut.upload(table.data(), table.size() * sizeof(float));
    b.routed_lut = std::move(lut);
  }
  std::vector<Buffer> keep;
  PackedRanks first{}, second{};
  // Slots are permanent and never recycled, so there is nothing to reserve:
  // every matrix keeps its own address for the life of the process, and all 20
  // of a layer's matrices stay live until the last kernel finishes.
  for (size_t i = 0; i < weights.size(); ++i) {
    const auto& w = weights[i];
    first.w[i] = static_cast<const uint8_t*>(
        b.stage_expert(w.w1, w.s1, matrix_bytes, keep));
    second.w[i] = static_cast<const uint8_t*>(
        b.stage_expert(w.w2, w.s2, matrix_bytes, keep));
  }
  // Reuse ordinary GEMV scratch: after W1 the input is dead, so W2 can
  // overwrite it. All three kernels execute on the same stream.
  b.x.upload(x.data(), x.size() * sizeof(float));
  auto* z = static_cast<float*>(b.x.p);
  auto* h = static_cast<float*>(b.y.p);
  // Staged fetch: bit-identical, cold-measured W1 -18% / W2 -49% versus the
  // byte-granular `routed_mv` (see the comment at `routed_mv_staged`).
  routed_mv_staged<true><<<dim3(hidden, ranks), 128>>>(first, z, h);
  check(hipGetLastError());
  routed_activation<<<hidden * ranks / 128, 128>>>(
      h, static_cast<const float*>(b.routed_lut.p));
  check(hipGetLastError());
  routed_mv_staged<false><<<dim3(latent, ranks), 128>>>(second, h, z);
  check(hipGetLastError());
  Vec out(latent * ranks);
  check(hipMemcpy(out.data(), z, out.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
  return out;
}
// The packed expert working set is fixed by the checkpoint: 44.625 GiB of
// E2M1 data plus its E8M0 scale plane (one byte per 16, i.e. one per 32
// elements). `stage_expert` stores both halves in the slab, so the slab must
// cover data + data/16 or the last experts never fit and are re-uploaded.
constexpr size_t kExpertDataBytes = 47915728896ULL;
constexpr size_t kExpertWorkingSetBytes =
    kExpertDataBytes + kExpertDataBytes / 16;
// Size the expert slab from what this box can actually give the model.
//
// `gufo::ext::HostAvailableBytes()` is the obvious source and is what an
// earlier version used, but on this box it returned 3.96 GiB while
// /proc/meminfo showed 120.1 GiB. It takes the minimum of host and cgroup
// availability, and the cgroup path (`CgroupAvailableBytes`) reports ~4 GiB:
// its `memory.current` includes this process's own page cache, and it is called
// with a `SIZE_MAX` host figure, so the clamp is `limit - used` on a
// pseudo-limit that is not the model's budget. The result was a 2.8 GiB slab
// instead of 47.4 and ~400 MiB of expert re-upload on every token.
//
// The sizer therefore reads MemAvailable itself, minus the CMA reservation the
// caller may need and minus this process's own outstanding device state.
size_t host_available_bytes() {
  // Parse line by line: a stream `>>` over /proc/meminfo desyncs, because the
  // value is followed by a literal "kB" that then reads as the next key and
  // fails the numeric extraction, ending the scan before MemAvailable.
  size_t available = 0;
  std::ifstream meminfo("/proc/meminfo");
  for (std::string line; std::getline(meminfo, line);) {
    if (line.rfind("MemAvailable:", 0) != 0)
      continue;
    available = size_t(std::strtoull(line.c_str() + 13, nullptr, 10)) * 1024;
    break;
  }
  if (!available)
    return 0;  // unreadable: fall back to a smaller slab
  // Keep a GiB clear for host state and staging.
  constexpr size_t reserve = 1ULL << 30;
  return available > reserve ? available - reserve : 0;
}
Device::Device()
    : Device([] {
        // The slab must hold the routed working set: 44.625 GiB of packed E2M1
        // data plus its E8M0 scale plane (one byte per 16), so data + data/16.
        // Never ask for more than that, whatever the box offers.
        return std::min(host_available_bytes(), kExpertWorkingSetBytes);
      }()) {}
Device::Device(size_t slab_bytes) : buffers(std::make_unique<Storage>()) {
  auto& b = *buffers;
  b.slab_capacity = slab_bytes;
  if (b.slab_capacity)
    b.slab = Buffer(b.slab_capacity);
}
Device::~Device() = default;
size_t Device::resident() const {
  return buffers->bytes + buffers->slab_used;
}
void Device::set_vector_gemv(bool on) {
  buffers->vector_gemv = on;
}
size_t Device::expert_cached_bytes() const {
  return buffers->slab_used;
}
size_t Device::expert_slab_capacity() const {
  return buffers->slab_capacity;
}
// Filling the slab up front turns ~2.3 GiB of per-token expert upload into a
// single sequential pass over the checkpoint. Without it the slab only holds
// what the first few tokens happened to touch, and every later token faults
// its own experts out of the file mapping - which is fast while the pages are
// in page cache and NVMe-bound once they are not. That is the single largest
// source of run-to-run variance in a decode measurement here.
void Device::preload_expert(const void* packed, const void* scale, size_t rows,
                            size_t cols) {
  auto& b = *buffers;
  const size_t n = rows * cols;
  if (n % 32 || n / 2 > (4096 * 768))
    throw std::invalid_argument("invalid preload matrix");
  const size_t data_bytes = n / 2;
  std::vector<Buffer> keep;
  (void)b.stage_expert(packed, scale, data_bytes, keep);
  if (!keep.empty())
    throw std::runtime_error("preload could not fit the expert slab");
}
const DeviceCounters& Device::counters() const {
  return buffers->counters;
}
void Device::reset_counters() {
  buffers->counters = DeviceCounters{};
}
Vec Device::dense(const void* w, const float* s, size_t rows, const Vec& x) {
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
        scale_weights<<<unsigned((n + 255) / 256), 256>>>(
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
  return b.run<false>(it->second.p, nullptr, rows, x);
}
Vec Device::expert(const void* w, const void* scale, size_t rows,
                   const Vec& x) {
  auto& b = *buffers;
  const size_t n = rows * x.size();
  if (x.size() % 32 || n > 4096 * 768 || n % 32)
    throw std::invalid_argument("invalid packed matrix");
  const size_t data_bytes = n / 2;
  std::vector<Buffer> keep;
  const auto* dev =
      static_cast<const std::byte*>(b.stage_expert(w, scale, data_bytes, keep));
  return b.run<true>(dev, reinterpret_cast<const uint8_t*>(dev) + data_bytes,
                     rows, x);
}
std::vector<Vec> Device::dense_tokens(const void* w, const float* s,
                                      size_t rows, const std::vector<Vec>& xs) {
  auto& b = *buffers;
  const size_t n = xs.size();
  if (n == 0 || n > size_t(kTokenGroup))
    throw std::invalid_argument("invalid token group");
  const size_t cols = xs[0].size();
  for (const auto& x : xs)
    if (x.size() != cols)
      throw std::invalid_argument("ragged token group");
  // Reuse the single-token path for the weight upload/scaling so both share one
  // cached copy, then run the grouped kernel against it.
  std::vector<Vec> out;
  if (n == 1) {
    out.push_back(dense(w, s, rows, xs[0]));
    return out;
  }
  auto [it, inserted] = b.dense.try_emplace(w, 2 * cols * rows);
  if (inserted) {
    it->second.upload(w, cols * rows * 2);
    if (s) {
      b.scales.upload(s, cols * rows / 32 * 4);
      scale_weights<<<unsigned((cols * rows + 255) / 256), 256>>>(
          static_cast<uint16_t*>(it->second.p), static_cast<float*>(b.scales.p),
          int(cols * rows));
      check(hipGetLastError());
    }
    b.bytes += 2 * cols * rows;
  }
  // Token-major staging: token j occupies [j*cols, (j+1)*cols).
  Buffer& in = b.tok_in;
  const size_t need = n * cols;
  if (!in.p || b.tok_in_n < need) {
    in = Buffer(need * sizeof(float));
    b.tok_in_n = need;
  }
  for (size_t j = 0; j < n; j++)
    check(hipMemcpy(static_cast<std::byte*>(in.p) + j * cols * sizeof(float),
                    xs[j].data(), cols * sizeof(float), hipMemcpyHostToDevice));
  Buffer& ob = b.tok_out;
  const size_t oneed = n * rows;
  if (!ob.p || b.tok_out_n < oneed) {
    ob = Buffer(oneed * sizeof(float));
    b.tok_out_n = oneed;
  }
  b.counters.launches += 1;
  mv_tokens<false><<<unsigned(rows), 128>>>(
      it->second.p, nullptr, static_cast<const float*>(in.p),
      static_cast<float*>(ob.p), int(cols), int(rows), int(n));
  check(hipGetLastError());
  std::vector<float> all(oneed);
  check(hipMemcpy(all.data(), ob.p, oneed * sizeof(float),
                  hipMemcpyDeviceToHost));
  out.resize(n);
  for (size_t j = 0; j < n; j++)
    out[j].assign(all.begin() + j * rows, all.begin() + (j + 1) * rows);
  return out;
}
std::vector<Vec> Device::gemv(const std::vector<GemvJob>& jobs) {
  std::vector<Vec> out(jobs.size());
  if (jobs.empty())
    return out;
  auto& b = *buffers;
  const size_t njobs = jobs.size();
  // A shared activation means every job reads the same vector: upload it once
  // and point every job's `x` at the same device address, instead of one copy
  // per job. Mixed-width job lists keep the legacy per-job layout.
  const bool shared_x =
      std::all_of(jobs.begin(), jobs.end(), [&](const GemvJob& j) {
        return j.x == jobs[0].x && j.cols == jobs[0].cols && !j.expert;
      });
  size_t total_rows = 0, total_in = 0;
  for (auto& j : jobs) {
    total_rows += j.rows;
    total_in += j.cols;
  }
  // All job inputs and outputs live in one pooled device buffer each, so a
  // decode loop allocates nothing.
  b.ensure(b.p_in, b.p_in_n, total_in, 4);
  b.ensure(b.p_out, b.p_out_n, total_rows, 4);

  // Cached descriptor fast path. GDP, sparse wq/wk/wv and gate/down issue the
  // same job list every token; when the signature matches a cached entry and
  // the pooled buffers have not moved, only the activation upload and the
  // kernel launch remain. The `mvBatch` geometry is identical, so results are
  // bit-identical by construction. Any mismatch rebuilds the tables.
  Device::Storage::GemvCache* hit = nullptr;
  if (shared_x) {
    for (auto& c : b.gemv_cache) {
      if (c.jobs.size() == njobs && c.in_p == b.p_in.p &&
          c.out_p == b.p_out.p && c.in_cap == b.p_in_n &&
          c.out_cap == b.p_out_n && c.total_rows == total_rows &&
          c.cols == jobs[0].cols) {
        bool same = true;
        for (size_t i = 0; i < njobs && same; i++)
          same = c.jobs[i].w == jobs[i].w && c.jobs[i].rows == jobs[i].rows &&
                 c.jobs[i].cols == jobs[i].cols;
        if (same) {
          hit = &c;
          break;
        }
      }
    }
  }
  // Resolve every dense weight to its cached device address once; the entry
  // is permanent, so the resolved `w` is stable across calls and cacheable.
  std::vector<Buffer> keep;
  auto resolve = [&](const GemvJob& j) -> std::pair<const void*, const void*> {
    const void* w = nullptr;
    const void* sc = nullptr;
    if (j.expert) {
      const size_t data_bytes = j.rows * j.cols / 2;
      const auto* base = static_cast<const std::byte*>(
          b.stage_expert(j.w, j.scale, data_bytes, keep));
      return {base, base + data_bytes};
    }
    auto it = b.dense.find(j.w);
    if (it == b.dense.end()) {
      const size_t n = j.rows * j.cols;
      auto [e, ok] = b.dense.try_emplace(j.w, 2 * n);
      e->second.upload(j.w, n * 2);
      if (j.scale) {
        Buffer gscale(n / 32 * 4);
        gscale.upload(j.scale, n / 32 * 4);
        scale_weights<<<unsigned((n + 255) / 256), 256>>>(
            static_cast<uint16_t*>(e->second.p), static_cast<float*>(gscale.p),
            int(n));
        check(hipGetLastError());
        keep.push_back(std::move(gscale));
      }
      b.bytes += 2 * n;
      it = e;
    }
    w = it->second.p;
    return std::pair{w, sc};
  };

  const void *tab_w, *tab_s, *tab_x, *tab_y, *tab_cols, *tab_offs, *tab_exp;
  if (hit) {
    tab_w = hit->tab_w.p;
    tab_s = hit->tab_s.p;
    tab_x = hit->tab_x.p;
    tab_y = hit->tab_y.p;
    tab_cols = hit->tab_cols.p;
    tab_offs = hit->tab_offs.p;
    tab_exp = hit->tab_exp.p;
    // One activation upload, one launch, one download: the round trips the
    // cached path still owns.
    b.counters.launches += 1;
    b.counters.h2d_calls += 1;
    b.counters.h2d_bytes += jobs[0].cols * 4;
    b.counters.d2h_calls += 1;
    b.counters.d2h_bytes += total_rows * 4;
  } else {
    std::vector<const void*> hw(njobs), hs(njobs), hx(njobs), hy(njobs);
    std::vector<int> hcols(njobs), hoffs(njobs), hexperts(njobs);
    size_t in_off = 0, out_off = 0;
    for (size_t i = 0; i < njobs; i++) {
      auto& j = jobs[i];
      if (!shared_x) {
        check(hipMemcpy(static_cast<std::byte*>(b.p_in.p) + in_off * 4, j.x,
                        j.cols * 4, hipMemcpyHostToDevice));
        hx[i] = static_cast<std::byte*>(b.p_in.p) + in_off * 4;
        in_off += j.cols;
      }
      auto [w, sc] = resolve(j);
      hw[i] = w;
      hs[i] = sc;
      hy[i] = static_cast<std::byte*>(b.p_out.p) + out_off * 4;
      hcols[i] = int(j.cols);
      hoffs[i] = int(out_off);
      hexperts[i] = j.expert ? 1 : 0;
      out_off += j.rows;
    }
    b.ensure(b.p_w, b.p_w_n, njobs, sizeof(void*));
    b.ensure(b.p_s, b.p_s_n, njobs, sizeof(void*));
    b.ensure(b.p_x, b.p_x_n, njobs, sizeof(void*));
    b.ensure(b.p_y, b.p_y_n, njobs, sizeof(void*));
    b.ensure(b.p_exp, b.p_exp_n, njobs, sizeof(int));
    if (shared_x) {
      // The pooled buffers may have been re-ensured above; capture addresses
      // after all growth.
      hx.assign(njobs, b.p_in.p);
    }
    b.p_w.upload(hw.data(), sizeof(void*) * njobs);
    b.p_s.upload(hs.data(), sizeof(void*) * njobs);
    b.p_x.upload(hx.data(), sizeof(void*) * njobs);
    b.p_y.upload(hy.data(), sizeof(void*) * njobs);
    b.p_exp.upload(hexperts.data(), sizeof(int) * njobs);
    Buffer dcols(sizeof(int) * njobs), doffs(sizeof(int) * njobs);
    dcols.upload(hcols.data(), sizeof(int) * njobs);
    doffs.upload(hoffs.data(), sizeof(int) * njobs);
    tab_w = b.p_w.p;
    tab_s = b.p_s.p;
    tab_x = b.p_x.p;
    tab_y = b.p_y.p;
    tab_cols = dcols.p;
    tab_offs = doffs.p;
    tab_exp = b.p_exp.p;
    // Count this launch. `gemv`/`mvBatch` did not increment `launches` at all,
    // so the counter could not see the saving from batching the projections
    // through this path. Count the batch as one launch, matching what it
    // replaces in round-trip terms.
    b.counters.launches += 1;
    b.counters.h2d_calls += shared_x ? 1 : njobs;
    b.counters.h2d_bytes += total_in * 4;
    b.counters.d2h_calls += 1;
    b.counters.d2h_bytes += total_rows * 4;
    if (shared_x) {
      // Keep the temporary tables alive for this call and remember a signature
      // for the fast path. Bounded: GDP, sparse and gate/down give 3 entries.
      b.gemv_cache.push_back(Device::Storage::GemvCache{});
      auto& c = b.gemv_cache.back();
      c.jobs = jobs;
      c.tab_w = std::move(b.p_w);
      c.tab_s = std::move(b.p_s);
      c.tab_x = std::move(b.p_x);
      c.tab_y = std::move(b.p_y);
      c.tab_exp = std::move(b.p_exp);
      c.tab_cols = std::move(dcols);
      c.tab_offs = std::move(doffs);
      c.in_p = b.p_in.p;
      c.out_p = b.p_out.p;
      c.in_cap = b.p_in_n;
      c.out_cap = b.p_out_n;
      c.total_rows = total_rows;
      c.cols = jobs[0].cols;
      // The pooled handles were moved-from: drop them so the next call
      // re-ensures fresh buffers rather than reusing stale pointers.
      b.p_w = Buffer();
      b.p_s = Buffer();
      b.p_x = Buffer();
      b.p_y = Buffer();
      b.p_exp = Buffer();
      b.p_w_n = b.p_s_n = b.p_x_n = b.p_y_n = b.p_exp_n = 0;
    }
    (void)keep;
  }
  // Shared activation: one upload serves every job.
  if (shared_x)
    b.p_in.upload(jobs[0].x, jobs[0].cols * 4);
  mvBatch<<<unsigned(total_rows), 128>>>(
      static_cast<const void* const*>(tab_w),
      static_cast<const uint8_t* const*>(tab_s),
      static_cast<const float* const*>(tab_x),
      static_cast<float* const*>(tab_y), static_cast<const int*>(tab_cols),
      static_cast<const int*>(tab_offs), static_cast<const int*>(tab_exp),
      int(njobs));
  check(hipGetLastError());
  std::vector<float> all(total_rows);
  check(
      hipMemcpy(all.data(), b.p_out.p, total_rows * 4, hipMemcpyDeviceToHost));
  size_t off = 0;
  for (size_t i = 0; i < njobs; i++) {
    out[i].assign(all.begin() + off, all.begin() + off + jobs[i].rows);
    off += jobs[i].rows;
  }
  return out;
}
}  // namespace nano
