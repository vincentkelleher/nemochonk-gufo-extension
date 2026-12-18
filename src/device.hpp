#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace nano {
using Vec = std::vector<float>;

// One matrix-vector product for a batched launch. `x` must stay alive and
// unchanged for the duration of the call.
struct GemvJob {
  const void* w;      // BF16 rows x cols, or packed E2M1 when expert
  const void* scale;  // nullptr for pre-scaled dense weights; fp32 block
                      // scales for dense, E8M0 bytes for packed experts
  const float* x;     // lanes * cols floats, one activation per lane
  size_t rows;
  size_t cols;
  bool expert = false;
  // Length of the `scale` table in its own element units (floats for dense,
  // bytes for packed). 0 means "not checked"; a nonzero value is validated
  // against the job shape before anything is uploaded.
  size_t scale_len = 0;
  // Number of activation lanes sharing one weight read. 1 is a plain GEMV.
  // Each lane's accumulation order is identical to the 1-lane case, so a tiled
  // prefill is bit-identical to the same tokens run through decode.
  size_t lanes = 1;
};

// Resource limits for one device instance. The production engine asks for
// automatic sizing (all fields zero); tests pass small explicit caps so a
// synthetic job never reserves a model-sized slab.
struct DeviceConfig {
  // Expert-weight slab in bytes. 0 selects the automatic production size.
  size_t slab_bytes = 0;
  // Upper bound on cached dense-weight bytes. 0 means unbounded.
  size_t dense_cache_bytes = 0;
  // Upper bound on the pooled per-launch scratch. 0 means auto-grow.
  size_t max_scratch_bytes = 0;
};

// Opt-in counters at the HIP wrapper boundary. One launch and one
// device-to-host copy per batched call is the property D1 depends on.
struct DeviceCounters {
  size_t launches = 0;
  size_t h2d_calls = 0, h2d_bytes = 0;
  size_t d2h_calls = 0, d2h_bytes = 0;
  size_t allocations = 0, allocated_bytes = 0;
};

struct Device {
  struct Storage;
  std::unique_ptr<Storage> buffers;
  Device();
  explicit Device(const DeviceConfig& config);
  ~Device();
  // Single GEMV. Dense weights are pre-scaled on first use; expert weights are
  // copied once into a device slab and reused until the slab is full.
  Vec dense(const void* bf, const void* scale, size_t rows, const Vec& x);
  Vec expert(const void* packed, const void* scale, size_t rows, const Vec& x);
  // All jobs in one launch and one device-to-host copy. Results are returned in
  // job order; each is bit-identical to the corresponding single call because
  // every dot product keeps its thread-per-element accumulation order.
  // Identical inputs are uploaded once per call. Unsupported layouts are
  // rejected before any device state is mutated.
  std::vector<Vec> gemv(const std::vector<GemvJob>& jobs);
  size_t resident() const;
  size_t expert_cached_bytes() const;
  const DeviceCounters& counters() const;
  void reset_counters();
};
}  // namespace nano
