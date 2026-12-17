#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <gufo/ext/host_budget.hpp>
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
__device__ float e2m1(unsigned code) {
  const float lut[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  return (code & 8 ? -1.f : 1.f) * lut[code & 7];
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
  Buffer x{12288 * 4}, y{262144 * 4}, scales{12288 * 96 * 4};
  std::unordered_map<const void*, Buffer> dense;
  size_t bytes = 0;
  // Expert weights copied once into a slab and reused; data precedes scales.
  struct Slot {
    size_t off;
  };
  Buffer slab;
  size_t slab_capacity = 0, slab_used = 0;
  std::unordered_map<const void*, Slot> experts;
  // Pooled batch scratch: grown once, then reused, so a phase costs no
  // allocation. Sizes are in elements.
  Buffer p_in, p_out, p_w, p_s, p_x, p_y, p_cols, p_offs, p_exp;
  size_t p_in_n = 0, p_out_n = 0, p_ptr_n = 0;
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
    x.upload(v.data(), v.size() * 4);
    mv<expert><<<unsigned(rows), 128>>>(w, scale, static_cast<float*>(x.p),
                                        static_cast<float*>(y.p),
                                        int(v.size()));
    check(hipGetLastError());
    Vec out(rows);
    check(hipMemcpy(out.data(), y.p, rows * 4, hipMemcpyDeviceToHost));
    return out;
  }
  // Copies an expert matrix into the slab the first time it is used, or into
  // throwaway buffers when the slab is full. Returns its device data address.
  const void* stage_expert(const void* w, const void* scale, size_t data_bytes,
                           std::vector<Buffer>& keep) {
    auto it = experts.find(w);
    if (it == experts.end() && slab.p &&
        slab_used + data_bytes + data_bytes / 16 <= slab_capacity) {
      const size_t need = data_bytes + data_bytes / 16;
      auto* base = static_cast<std::byte*>(slab.p) + slab_used;
      check(hipMemcpy(base, w, data_bytes, hipMemcpyHostToDevice));
      check(hipMemcpy(base + data_bytes, scale, need - data_bytes,
                      hipMemcpyHostToDevice));
      it = experts.emplace(w, Slot{slab_used}).first;
      slab_used += need;
    }
    if (it != experts.end())
      return static_cast<std::byte*>(slab.p) + it->second.off;
    keep.emplace_back(data_bytes + data_bytes / 16);
    keep.back().upload(w, data_bytes);
    check(hipMemcpy(static_cast<std::byte*>(keep.back().p) + data_bytes, scale,
                    data_bytes / 16, hipMemcpyHostToDevice));
    return keep.back().p;
  }
};
Device::Device() : buffers(std::make_unique<Storage>()) {
  // Reserve a device slab for packed expert weights: as much of the 44.6 GiB
  // payload as the host can spare, leaving room for host state and staging.
  size_t avail = 0;
  try {
    avail = gufo::ext::HostAvailableBytes();
  } catch (...) {
  }
  auto& b = *buffers;
  const size_t wanted = avail > (18ULL << 30) ? avail - (14ULL << 30) : 0;
  b.slab_capacity = std::min<size_t>(wanted, 40ULL << 30);
  if (b.slab_capacity)
    b.slab = Buffer(b.slab_capacity);
}
Device::~Device() = default;
size_t Device::resident() const {
  return buffers->bytes + buffers->slab_used;
}
size_t Device::expert_cached_bytes() const {
  return buffers->slab_used;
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
std::vector<Vec> Device::gemv(const std::vector<GemvJob>& jobs) {
  std::vector<Vec> out(jobs.size());
  if (jobs.empty())
    return out;
  auto& b = *buffers;
  const size_t njobs = jobs.size();
  size_t total_rows = 0, total_in = 0;
  for (auto& j : jobs) {
    total_rows += j.rows;
    total_in += j.cols;
  }
  // All job inputs and outputs live in one pooled device buffer each, so a
  // decode loop allocates nothing.
  b.ensure(b.p_in, b.p_in_n, total_in, 4);
  b.ensure(b.p_out, b.p_out_n, total_rows, 4);
  b.ensure(b.p_w, b.p_ptr_n, njobs, sizeof(void*));
  b.ensure(b.p_s, b.p_ptr_n, njobs, sizeof(void*));
  b.ensure(b.p_x, b.p_ptr_n, njobs, sizeof(void*));
  b.ensure(b.p_y, b.p_ptr_n, njobs, sizeof(void*));
  b.ensure(b.p_exp, b.p_ptr_n, njobs, sizeof(int));

  std::vector<const void*> hw(njobs), hs(njobs), hx(njobs), hy(njobs);
  std::vector<int> hcols(njobs), hoffs(njobs), hexperts(njobs);
  std::vector<Buffer> keep;
  size_t in_off = 0, out_off = 0;
  for (size_t i = 0; i < njobs; i++) {
    auto& j = jobs[i];
    check(hipMemcpy(static_cast<std::byte*>(b.p_in.p) + in_off * 4, j.x,
                    j.cols * 4, hipMemcpyHostToDevice));
    const void* w = nullptr;
    const void* sc = nullptr;
    if (j.expert) {
      const size_t data_bytes = j.rows * j.cols / 2;
      const auto* base = static_cast<const std::byte*>(
          b.stage_expert(j.w, j.scale, data_bytes, keep));
      w = base;
      sc = base + data_bytes;
    } else {
      auto it = b.dense.find(j.w);
      if (it == b.dense.end()) {
        const size_t n = j.rows * j.cols;
        auto [e, ok] = b.dense.try_emplace(j.w, 2 * n);
        e->second.upload(j.w, n * 2);
        if (j.scale) {
          Buffer gscale(n / 32 * 4);
          gscale.upload(j.scale, n / 32 * 4);
          scale_weights<<<unsigned((n + 255) / 256), 256>>>(
              static_cast<uint16_t*>(e->second.p),
              static_cast<float*>(gscale.p), int(n));
          check(hipGetLastError());
          keep.push_back(std::move(gscale));
        }
        b.bytes += 2 * n;
        it = e;
      }
      w = it->second.p;
    }
    hw[i] = w;
    hs[i] = sc;
    hx[i] = static_cast<std::byte*>(b.p_in.p) + in_off * 4;
    hy[i] = static_cast<std::byte*>(b.p_out.p) + out_off * 4;
    hcols[i] = int(j.cols);
    hoffs[i] = int(out_off);
    hexperts[i] = j.expert ? 1 : 0;
    in_off += j.cols;
    out_off += j.rows;
  }
  // Upload the per-job pointer and integer tables into the pooled buffers.
  b.p_w.upload(hw.data(), sizeof(void*) * njobs);
  b.p_s.upload(hs.data(), sizeof(void*) * njobs);
  b.p_x.upload(hx.data(), sizeof(void*) * njobs);
  b.p_y.upload(hy.data(), sizeof(void*) * njobs);
  b.p_exp.upload(hexperts.data(), sizeof(int) * njobs);
  Buffer dcols(sizeof(int) * njobs), doffs(sizeof(int) * njobs);
  dcols.upload(hcols.data(), sizeof(int) * njobs);
  doffs.upload(hoffs.data(), sizeof(int) * njobs);
  mvBatch<<<unsigned(total_rows), 128>>>(
      static_cast<const void* const*>(b.p_w.p),
      static_cast<const uint8_t* const*>(b.p_s.p),
      static_cast<const float* const*>(b.p_x.p),
      static_cast<float* const*>(b.p_y.p), static_cast<const int*>(dcols.p),
      static_cast<const int*>(doffs.p), static_cast<const int*>(b.p_exp.p),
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
