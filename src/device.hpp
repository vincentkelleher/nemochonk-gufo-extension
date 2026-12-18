#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace nano {
using Vec = std::vector<float>;

// One matrix-vector product for a batched launch. `x` must stay alive and
// unchanged for the duration of the call.
struct GemvJob {
  const void* w;       // BF16 rows x cols, or packed E2M1 when expert
  const float* scale;  // nullptr for pre-scaled dense weights
  const float* x;      // cols floats
  size_t rows;
  size_t cols;
  bool expert = false;
};

// Native packed W1 (4096 x 768) and W2 (768 x 4096), with independent
// E8M0 planes. The caller retains the immutable weights for the device
// lifetime.
struct ExpertPair {
  const void *w1, *s1, *w2, *s2;
};
using ExpertPairs = std::array<ExpertPair, 10>;
Vec routed_tables();
// Boundary counters for diagnosing where a token's time goes. Cheap; the
// steady-state decode loop does not reset them unless asked.
struct DeviceCounters {
  size_t launches = 0;
  size_t h2d_calls = 0, h2d_bytes = 0;
  size_t d2h_calls = 0, d2h_bytes = 0;
  // Expert cache behaviour. A correct bounded cache leaves both at their
  // steady-state value: no device allocation and no eviction once the working
  // set is resident.
  size_t expert_mallocs = 0;
  size_t expert_evictions = 0;
};
struct Device {
  struct Storage;
  std::unique_ptr<Storage> buffers;
  Device();
  explicit Device(size_t slab_bytes);
  const DeviceCounters& counters() const;
  void reset_counters();
  Vec routed(const ExpertPairs& weights, const Vec& x);
  // Sparse attention for all heads in one launch. `q` is heads*256, `keys` and
  // `values` are n*256 row-major as the gather builds them, and the result is
  // heads*256. Returns an empty vector (host must fall back) if allocation
  // fails, so a device problem cannot silently produce wrong attention.
  Vec attention(const Vec& q, const Vec& keys, const Vec& values,
                size_t n) const;
  // Attention straight from the quantized cache rows. `rows` points at
  // `history` rows in the cache's own layout and `ids` selects up to `n` of
  // them; the kernel needs the whole table because ids index into it.
  // `epoch` keys the device-resident history cache; bump it after the host
  // restages the table. Returns empty (host must fall back) on failure.
  Vec attention_quantized(const Vec& q, const void* rows, size_t history,
                          const int* ids, size_t n, uint64_t epoch) const;
  // Indexer scoring over every historical row. `rows` is `history` rows in
  // the cache layout, `iq` is 512 floats (four 128-wide query heads) and `wt`
  // is the four learned head weights. Returns `history` scores, or empty on
  // failure.
  Vec indexer_scores(const Vec& iq, const Vec& wt, const void* rows,
                     size_t history, uint64_t epoch) const;
  ~Device();
  // Single GEMV. Dense weights are pre-scaled on first use; expert weights are
  // copied once into a device slab and reused until the slab is full.
  Vec dense(const void* bf, const float* scale, size_t rows, const Vec& x);
  // `x.size()` tokens through one weight read. `xs[j]` is token j's activation
  // vector; results come back in the same order. Each result is bit-identical
  // to the corresponding single-token `dense` call.
  std::vector<Vec> dense_tokens(const void* bf, const float* scale, size_t rows,
                                const std::vector<Vec>& xs);
  // Opt-in staged-fetch dense GEMV: 128-bit weight loads staged through shared
  // memory, with the reduction order unchanged so results stay bit-identical.
  void set_vector_gemv(bool on);
  Vec expert(const void* packed, const void* scale, size_t rows, const Vec& x);
  // All jobs in one launch and one device-to-host copy. Results are returned in
  // job order; each is bit-identical to the corresponding single call because
  // every dot product keeps its thread-per-element accumulation order.
  std::vector<Vec> gemv(const std::vector<GemvJob>& jobs);
  size_t resident() const;
  size_t expert_cached_bytes() const;
  // Store one packed expert matrix in the slab permanently. Used to fill the
  // working set at load time, while the checkpoint is still in page cache and
  // the read is sequential, instead of faulting experts back off NVMe on every
  // token.
  void preload_expert(const void* packed, const void* scale, size_t rows,
                      size_t cols);
  // Total slab the device reserved for packed expert weights. The full
  // working set is 44.6 GiB; anything less means experts are re-uploaded.
  // working set is 44.6 GiB; anything less means experts are recycled.
  size_t expert_slab_capacity() const;
};
}  // namespace nano
