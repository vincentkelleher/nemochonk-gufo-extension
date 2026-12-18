// Expert residency: a slab smaller than the working set must not turn every
// access into a fresh hipMalloc + upload. A bounded LRU slot pool has to reuse
// slab bytes, so a steady state costs no allocation and, once a working set
// fits, no transfer at all.
//
// Usage: nemochonk_residency_test [--verbose]
#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "engine.hpp"

using namespace nano;
namespace {
void require(bool v, const char* what) {
  if (!v)
    throw std::runtime_error(what);
}
// Packed E2M1 rows x cols with its E8M0 scales: deterministic, no checkpoint.
struct Expert {
  std::vector<uint8_t> data, scale;
};
Expert make_expert(unsigned seed, size_t rows, size_t cols) {
  Expert e{std::vector<uint8_t>(rows * cols / 2),
           std::vector<uint8_t>(rows * cols / 32)};
  unsigned rng = seed;
  for (auto& byte : e.data) {
    rng = 1664525u * rng + 1013904223u;
    byte = rng >> 24;
  }
  for (size_t i = 0; i < e.scale.size(); ++i)
    e.scale[i] = uint8_t(116 + (seed + i) % 7);
  return e;
}
Vec activation(size_t cols) {
  Vec x(cols);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = float(int(i % 23) - 11) / 8;
  return x;
}
bool same(const Vec& a, const Vec& b) {
  return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4);
}
}  // namespace
int main(int argc, char**) {
  const bool verbose = argc > 1;
  constexpr size_t rows = 256, cols = 64, pool = 12, working = 3;
  const size_t slot_bytes = rows * cols / 2 + rows * cols / 32;
  std::vector<Expert> experts;
  for (size_t i = 0; i < pool; i++)
    experts.push_back(make_expert(unsigned(7 + 31 * i), rows, cols));
  const Vec x = activation(cols);

  // Reference: a slab that holds every expert at once, so each is uploaded once
  // and never recycled. This is the bit-exact baseline for every other device.
  Device reference(pool * slot_bytes * 2);
  std::vector<Vec> want;
  for (auto& e : experts)
    want.push_back(reference.expert(e.data.data(), e.scale.data(), rows, x));
  require(reference.counters().expert_mallocs == 0,
          "reference device allocated a throwaway buffer");
  require(reference.counters().expert_evictions == 0,
          "reference device evicted a resident expert");

  // (1) Steady state. A slab already exhausted by decoy experts must still
  // settle into zero uploads for a small working set: slots are recycled, not
  // leaked. This is the decode-loop shape — the slab is full long before the
  // real routing pattern repeats.
  constexpr size_t slab_slots = 5;
  Device tiny(slab_slots * slot_bytes);
  require(tiny.expert_slab_capacity() == slab_slots * slot_bytes,
          "slab capacity not honoured");
  const auto& c = tiny.counters();
  // Fill every slot with experts the working set will not reuse.
  for (size_t id = pool - slab_slots; id < pool; ++id)
    (void)tiny.expert(experts[id].data.data(), experts[id].scale.data(), rows,
                      x);
  require(tiny.counters().expert_mallocs == 0,
          "decoy pass exhausted the slab into throwaway buffers");
  require(tiny.expert_cached_bytes() == slab_slots * slot_bytes,
          "decoy pass did not fill the slab");
  tiny.reset_counters();
  size_t h2d_calls_before_pass = 0, evictions_before_pass = 0;
  for (size_t id = 0; id < working; ++id) {
    auto got =
        tiny.expert(experts[id].data.data(), experts[id].scale.data(), rows, x);
    require(same(got, want[id]),
            "cold expert output differs from a fresh upload");
  }
  for (int pass = 0; pass < 4; ++pass) {
    for (size_t id = 0; id < working; ++id) {
      auto got = tiny.expert(experts[id].data.data(), experts[id].scale.data(),
                             rows, x);
      require(same(got, want[id]),
              "resident expert output differs from a fresh upload");
    }
    if (verbose)
      std::cout << "steady pass " << pass << ": h2d calls " << c.h2d_calls
                << " h2d MiB " << double(c.h2d_bytes) / (1 << 20) << " mallocs "
                << c.expert_mallocs << " evictions " << c.expert_evictions
                << '\n';
    // The stop-growing assertion: once the working set has been seen, decode
    // must stop moving expert weights.
    const size_t settled = c.h2d_calls;
    if (pass) {
      require(settled == h2d_calls_before_pass,
              "steady state kept uploading expert weights");
      require(c.expert_mallocs == 0,
              "steady state allocated a throwaway buffer");
      require(c.expert_evictions == evictions_before_pass,
              "steady state evicted a resident expert");
    }
    h2d_calls_before_pass = settled;
    evictions_before_pass = c.expert_evictions;
  }

  // (2) Churn: the whole pool against five slots, from a cold device. Every
  // access misses, but the cost is bounded by the working set and nothing is
  // allocated per call.
  Device churn(slab_slots * slot_bytes);
  const auto& cc = churn.counters();
  size_t previous = 0;
  for (int pass = 0; pass < 3; ++pass) {
    for (size_t id = 0; id < pool; ++id) {
      auto got = churn.expert(experts[id].data.data(), experts[id].scale.data(),
                              rows, x);
      // A recycled slot must be bit-identical to a fresh upload.
      require(same(got, want[id]),
              "recycled slot output differs from a fresh upload");
    }
    const size_t calls = cc.h2d_calls - previous;
    previous = cc.h2d_calls;
    if (verbose)
      std::cout << "churn pass " << pass << ": h2d calls/step " << calls
                << " mallocs " << cc.expert_mallocs << " evictions "
                << cc.expert_evictions << std::endl;
    require(calls == 2 * pool,
            "churn did not upload exactly the pass's experts");
    require(cc.expert_mallocs == 0,
            "churn allocated throwaway buffers instead of reusing slots");
  }
  require(cc.expert_evictions > 0, "churn never recycled a slot");
  // A full rotation costs the same every time: a bounded cache, not a leak.
  churn.reset_counters();
  for (size_t id = 0; id < pool; ++id)
    (void)churn.expert(experts[id].data.data(), experts[id].scale.data(), rows,
                       x);
  const size_t first = cc.h2d_calls;
  const size_t first_evictions = cc.expert_evictions;
  for (size_t id = 0; id < pool; ++id)
    (void)churn.expert(experts[id].data.data(), experts[id].scale.data(), rows,
                       x);
  const size_t second = cc.h2d_calls - first;
  if (verbose)
    std::cout << "bounded: pass1 " << first << " pass2 " << second << " calls, "
              << first_evictions << " evictions in pass 1" << std::endl;
  require(first == second, "a full rotation changed cost between passes");
  require(cc.expert_mallocs == 0, "bounded rotation allocated buffers");

  // (3) An expert larger than the whole slab cannot be resident. It must still
  // answer correctly through the fallback, and the fallback must be counted.
  Device small(4u << 10);
  auto got =
      small.expert(experts[0].data.data(), experts[0].scale.data(), rows, x);
  require(same(got, want[0]), "oversized expert produced a wrong answer");
  require(small.counters().expert_mallocs == 1,
          "oversized expert did not report its fallback buffer");
  // Repeats of an oversized expert must not accumulate allocations either.
  for (int i = 0; i < 3; ++i)
    (void)small.expert(experts[0].data.data(), experts[0].scale.data(), rows,
                       x);
  require(small.counters().expert_mallocs == 4,
          "fallback buffer was not one allocation per call");

  std::cout << "expert residency: no steady-state upload, LRU churn, "
               "bit-identical reuse\n";
}
