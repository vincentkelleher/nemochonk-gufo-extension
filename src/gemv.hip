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
// Fused batch: blockIdx.x selects a (job, row, lane) triple through a
// per-job prefix-sum table, so one launch covers every projection of an engine
// phase. Each job's inputs are already staged in one device buffer.
__global__ void mvBatch(const void* const* ws, const uint8_t* const* scales,
                        const float* const* xs, float* const* ys,
                        const int* cols, const int* rows, const int* offs,
                        const int* experts, const int* lanes, int jobs) {
  int job = 0;
  while (job + 1 < jobs && unsigned(offs[job + 1]) <= blockIdx.x)
    job++;
  const int block = int(blockIdx.x) - offs[job];
  const int l = lanes[job], row = block / l, lane = block % l;
  const float* x = xs[job] + size_t(lane) * size_t(cols[job]);
  // Outputs are lane-major inside a job's slice: [lane][row].
  float* y = ys[job] + size_t(lane) * size_t(rows[job]);
  if (experts[job])
    rowdot<true>(ws[job], scales[job], x, row, cols[job], y);
  else
    rowdot<false>(ws[job], scales[job], x, row, cols[job], y);
}
// Bounds that keep one launch representable in `int` indices and inside what
// the engine ever asks for.
constexpr size_t kMaxDenseCols = 12288, kMaxDenseRows = 262144;
constexpr size_t kMaxJobs = 4096, kMaxBatchRows = 1u << 21;
}  // namespace
struct Device::Storage {
  DeviceConfig config;
  DeviceCounters counters;
  // One table per element type, each with its own capacity, so growing the
  // pointer tables can never leave a sibling table null.
  struct Table {
    Buffer buf;
    size_t cap = 0, elem = 1;
    explicit Table(size_t e) : elem(e) {}
  };
  Table p_in{4}, p_out{4}, p_w{sizeof(void*)}, p_s{sizeof(void*)},
      p_x{sizeof(void*)}, p_y{sizeof(void*)}, p_cols{sizeof(int)},
      p_rows{sizeof(int)}, p_offs{sizeof(int)}, p_exp{sizeof(int)},
      p_lanes{sizeof(int)};
  // Scalar-path scratch, grown on first use only.
  Table x_buf{sizeof(float)}, y_buf{sizeof(float)}, s_buf{sizeof(float)};
  std::unordered_map<const void*, Buffer> dense;
  size_t bytes = 0;
  // Expert weights copied once into a slab and reused; data precedes scales.
  struct Slot {
    size_t off;
  };
  Buffer slab;
  size_t slab_capacity = 0, slab_used = 0;
  std::unordered_map<const void*, Slot> experts;

  // Allocate a device buffer. `limit` (when nonzero) bounds this buffer alone;
  // pooled scratch passes the configured scratch cap, while weight caches are
  // bounded by their own budgets.
  Buffer alloc(size_t bytes, size_t limit = 0) {
    Buffer b;
    if (!bytes)
      return b;
    if (limit && bytes > limit)
      throw std::runtime_error("device allocation exceeds the configured cap");
    check(hipMalloc(&b.p, bytes));
    counters.allocations++;
    counters.allocated_bytes += bytes;
    return b;
  }
  // Grow a pooled table to at least `n` elements. Growth is geometric so a
  // steady-state phase performs no allocation.
  Buffer& ensure(Table& t, size_t n) {
    if (t.cap >= n && (t.buf.p || !n))
      return t.buf;
    const size_t cap = std::max(n, t.cap * 2);
    t.buf = alloc(cap * t.elem, config.max_scratch_bytes);
    t.cap = cap;
    return t.buf;
  }

  template<bool expert>
  Vec run(const void* w, const uint8_t* scale, size_t rows, const Vec& v,
          bool counters_on = true) {
    if (v.size() > kMaxDenseCols || rows > kMaxDenseRows || rows == 0 ||
        v.empty())
      throw std::invalid_argument("invalid projection");
    auto& xb = ensure(x_buf, v.size());
    auto& yb = ensure(y_buf, rows);
    xb.upload(v.data(), v.size() * 4);
    if (counters_on) {
      counters.h2d_calls++;
      counters.h2d_bytes += v.size() * 4;
    }
    mv<expert><<<unsigned(rows), 128>>>(w, scale, static_cast<float*>(xb.p),
                                        static_cast<float*>(yb.p),
                                        int(v.size()));
    check(hipGetLastError());
    if (counters_on)
      counters.launches++;
    Vec out(rows);
    check(hipMemcpy(out.data(), yb.p, rows * 4, hipMemcpyDeviceToHost));
    if (counters_on) {
      counters.d2h_calls++;
      counters.d2h_bytes += rows * 4;
    }
    return out;
  }
  // Copies an expert matrix into the slab the first time it is used, or into
  // throwaway buffers when the slab is full. Returns its device data address.
  const void* stage_expert(const void* w, const void* scale, size_t data_bytes,
                           std::vector<Buffer>& keep) {
    auto it = experts.find(w);
    const size_t need = data_bytes + data_bytes / 16;
    if (it == experts.end() && slab.p && slab_used + need <= slab_capacity) {
      auto* base = static_cast<std::byte*>(slab.p) + slab_used;
      check(hipMemcpy(base, w, data_bytes, hipMemcpyHostToDevice));
      check(hipMemcpy(base + data_bytes, scale, need - data_bytes,
                      hipMemcpyHostToDevice));
      counters.h2d_calls += 2;
      counters.h2d_bytes += need;
      it = experts.emplace(w, Slot{slab_used}).first;
      slab_used += need;
    }
    if (it != experts.end())
      return static_cast<std::byte*>(slab.p) + it->second.off;
    keep.push_back(alloc(need));
    keep.back().upload(w, data_bytes);
    check(hipMemcpy(static_cast<std::byte*>(keep.back().p) + data_bytes, scale,
                    data_bytes / 16, hipMemcpyHostToDevice));
    counters.h2d_calls += 2;
    counters.h2d_bytes += need;
    return keep.back().p;
  }
  // Resolve (or lazily upload) a dense matrix and return its device address.
  const void* stage_dense(const void* w, const void* scale, size_t rows,
                          size_t cols) {
    auto it = dense.find(w);
    if (it != dense.end())
      return it->second.p;
    const size_t n = rows * cols;
    if (config.dense_cache_bytes && bytes + 2 * n > config.dense_cache_bytes)
      throw std::runtime_error("dense weight cache limit reached");
    auto [e, ok] = dense.try_emplace(w, Buffer());
    if (!ok)
      return e->second.p;
    try {
      e->second = alloc(2 * n);
      e->second.upload(w, n * 2);
      counters.h2d_calls++;
      counters.h2d_bytes += n * 2;
      if (scale) {
        auto& st = ensure(s_buf, n / 32);
        st.upload(scale, n / 32 * 4);
        counters.h2d_calls++;
        counters.h2d_bytes += n / 32 * 4;
        scale_weights<<<unsigned((n + 255) / 256), 256>>>(
            static_cast<uint16_t*>(e->second.p), static_cast<float*>(st.p),
            int(n));
        check(hipGetLastError());
        counters.launches++;
      }
      bytes += 2 * n;
    } catch (...) {
      (void)hipFree(e->second.p);
      dense.erase(e);
      throw;
    }
    return dense.at(w).p;
  }
};
Device::Device() : Device(DeviceConfig{}) {}
Device::Device(const DeviceConfig& config)
    : buffers(std::make_unique<Storage>()) {
  auto& b = *buffers;
  b.config = config;
  // Reserve a device slab for packed expert weights: as much of the 44.6 GiB
  // payload as the host can spare, leaving room for host state and staging.
  // An explicit slab_bytes (tests) skips the host probe entirely.
  size_t capacity = config.slab_bytes;
  if (!capacity && !config.slab_bytes) {
    size_t avail = 0;
    try {
      avail = gufo::ext::HostAvailableBytes();
    } catch (...) {
    }
    const size_t wanted = avail > (18ULL << 30) ? avail - (14ULL << 30) : 0;
    capacity = std::min<size_t>(wanted, 40ULL << 30);
  }
  b.slab_capacity = capacity;
  if (capacity) {
    b.slab = b.alloc(capacity);
  }
}
Device::~Device() = default;
size_t Device::resident() const {
  return buffers->bytes + buffers->slab_used;
}
size_t Device::expert_cached_bytes() const {
  return buffers->slab_used;
}
const DeviceCounters& Device::counters() const {
  return buffers->counters;
}
void Device::reset_counters() {
  buffers->counters = DeviceCounters{};
}
Vec Device::dense(const void* w, const void* s, size_t rows, const Vec& x) {
  auto& b = *buffers;
  if (x.empty() || x.size() > kMaxDenseCols || rows == 0 ||
      rows > kMaxDenseRows)
    throw std::invalid_argument("invalid projection");
  const size_t n = x.size() * rows;
  if (s && n % 32)
    throw std::invalid_argument("invalid block scales");
  const auto* dev =
      static_cast<const std::uint16_t*>(b.stage_dense(w, s, rows, x.size()));
  return b.run<false>(dev, nullptr, rows, x);
}
Vec Device::expert(const void* w, const void* scale, size_t rows,
                   const Vec& x) {
  auto& b = *buffers;
  if (x.empty() || rows == 0)
    throw std::invalid_argument("invalid packed matrix");
  const size_t n = rows * x.size();
  if (x.size() % 32 || n > 4096 * 768 || n % 32)
    throw std::invalid_argument("invalid packed matrix");
  const size_t data_bytes = n / 2;
  std::vector<Buffer> keep;
  const auto* dev =
      static_cast<const std::byte*>(b.stage_expert(w, scale, data_bytes, keep));
  return b.run<true>(dev, reinterpret_cast<const uint8_t*>(dev) + data_bytes,
                     rows, x, false);
}
std::vector<Vec> Device::gemv(const std::vector<GemvJob>& jobs) {
  std::vector<Vec> out(jobs.size());
  if (jobs.empty())
    return out;
  auto& b = *buffers;
  const size_t njobs = jobs.size();
  // Validate every job before any device state changes, so a rejected batch
  // leaves caches, tables and counters untouched.
  if (njobs > kMaxJobs)
    throw std::invalid_argument("too many batched projections");
  size_t total_rows = 0, total_in = 0;
  for (auto& j : jobs) {
    if (!j.w || !j.x || j.rows == 0 || j.cols == 0 || j.lanes == 0)
      throw std::invalid_argument("invalid batched projection");
    if (j.lanes > 64)
      throw std::invalid_argument("batched lane count out of range");
    if (j.expert) {
      if (j.cols % 32 || j.cols % 2 || j.rows * j.cols > 4096 * 768)
        throw std::invalid_argument("invalid packed batch job");
      if (!j.scale)
        throw std::invalid_argument("packed batch job needs a scale table");
      if (j.scale_len && j.scale_len != j.rows * j.cols / 32)
        throw std::invalid_argument("truncated packed scale table");
    } else {
      if (j.cols > kMaxDenseCols || j.rows > kMaxDenseRows)
        throw std::invalid_argument("invalid dense batch job");
      if (j.scale) {
        if ((j.rows * j.cols) % 32)
          throw std::invalid_argument("invalid batched block scales");
        if (j.scale_len && j.scale_len != j.rows * j.cols / 32)
          throw std::invalid_argument("truncated block scale table");
      }
    }
    total_rows += j.rows * j.lanes;
    total_in += j.cols * j.lanes;
  }
  if (total_rows > kMaxBatchRows)
    throw std::invalid_argument("batched row count overflow");
  // All job inputs and outputs live in one pooled device buffer each; the
  // pointer, offset and column tables are pooled too, so a decode loop
  // allocates nothing after warmup.
  auto& in = b.ensure(b.p_in, total_in);
  auto& os = b.ensure(b.p_out, total_rows);
  auto& dw = b.ensure(b.p_w, njobs);
  auto& ds = b.ensure(b.p_s, njobs);
  auto& dx = b.ensure(b.p_x, njobs);
  auto& dy = b.ensure(b.p_y, njobs);
  auto& dcols = b.ensure(b.p_cols, njobs);
  auto& drows = b.ensure(b.p_rows, njobs);
  auto& doffs = b.ensure(b.p_offs, njobs);
  auto& dexp = b.ensure(b.p_exp, njobs);
  auto& dlanes = b.ensure(b.p_lanes, njobs);

  std::vector<const void*> hw(njobs), hs(njobs), hx(njobs), hy(njobs);
  std::vector<int> hcols(njobs), hrows(njobs), hoffs(njobs), hexperts(njobs),
      hlanes(njobs);
  std::vector<Buffer> keep;
  // Identical (address, element count) inputs inside one call are uploaded
  // once; six GDP projections over one activation therefore cost one copy.
  struct Staged {
    const float* p;
    size_t len, off;
  };
  std::vector<Staged> staged;
  size_t in_off = 0, out_off = 0, h2d_bytes = 0;
  for (size_t i = 0; i < njobs; i++) {
    auto& j = jobs[i];
    const size_t len = j.cols * j.lanes;
    size_t off = in_off;
    for (auto& s : staged)
      if (s.p == j.x && s.len == len) {
        off = s.off;
        break;
      }
    if (off == in_off) {
      check(hipMemcpy(static_cast<std::byte*>(in.p) + in_off * 4, j.x, len * 4,
                      hipMemcpyHostToDevice));
      b.counters.h2d_calls++;
      h2d_bytes += len * 4;
      staged.push_back({j.x, len, in_off});
    }
    const void* w = nullptr;
    const void* sc = nullptr;
    if (j.expert) {
      const size_t data_bytes = j.rows * j.cols / 2;
      const auto* base = static_cast<const std::byte*>(
          b.stage_expert(j.w, j.scale, data_bytes, keep));
      w = base;
      sc = base + data_bytes;
    } else {
      w = b.stage_dense(j.w, j.scale, j.rows, j.cols);
    }
    hw[i] = w;
    hs[i] = sc;
    hx[i] = static_cast<std::byte*>(in.p) + off * 4;
    hy[i] = static_cast<std::byte*>(os.p) + out_off * 4;
    hcols[i] = int(j.cols);
    hrows[i] = int(j.rows);
    hoffs[i] = int(out_off);
    hexperts[i] = j.expert ? 1 : 0;
    hlanes[i] = int(j.lanes);
    in_off += len;
    out_off += j.rows * j.lanes;
  }
  b.counters.h2d_bytes += h2d_bytes;
  dw.upload(hw.data(), sizeof(void*) * njobs);
  ds.upload(hs.data(), sizeof(void*) * njobs);
  dx.upload(hx.data(), sizeof(void*) * njobs);
  dy.upload(hy.data(), sizeof(void*) * njobs);
  dcols.upload(hcols.data(), sizeof(int) * njobs);
  drows.upload(hrows.data(), sizeof(int) * njobs);
  doffs.upload(hoffs.data(), sizeof(int) * njobs);
  dexp.upload(hexperts.data(), sizeof(int) * njobs);
  dlanes.upload(hlanes.data(), sizeof(int) * njobs);
  b.counters.h2d_calls += 9;
  b.counters.h2d_bytes += 9 * njobs * size_t(sizeof(int));
  mvBatch<<<unsigned(total_rows), 128>>>(
      static_cast<const void* const*>(dw.p),
      static_cast<const uint8_t* const*>(ds.p),
      static_cast<const float* const*>(dx.p), static_cast<float* const*>(dy.p),
      static_cast<const int*>(dcols.p), static_cast<const int*>(drows.p),
      static_cast<const int*>(doffs.p), static_cast<const int*>(dexp.p),
      static_cast<const int*>(dlanes.p), int(njobs));
  check(hipGetLastError());
  b.counters.launches++;
  std::vector<float> all(total_rows);
  check(hipMemcpy(all.data(), os.p, total_rows * 4, hipMemcpyDeviceToHost));
  b.counters.d2h_calls++;
  b.counters.d2h_bytes += total_rows * 4;
  size_t off = 0;
  for (size_t i = 0; i < njobs; i++) {
    const size_t n = jobs[i].rows * jobs[i].lanes;
    out[i].assign(all.begin() + off, all.begin() + off + n);
    off += n;
  }
  return out;
}
}  // namespace nano
