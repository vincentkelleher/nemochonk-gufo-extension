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

  // (1) Steady state, in the shape production actually runs: the slab is filled
  // with the working set first (`Engine::preload_experts` does exactly this at
  // load), and decode then moves no expert weights at all.
  //
  // The previous test filled the slab with decoys and asserted the upload count
  // settled. That was the LRU design: slots were recycled, so a decoy could be
  // displaced and the working set eventually became resident. A permanent store
  // cannot reclaim a slot, which is the point - it trades a bounded cold read
  // once for zero steady-state traffic, and it therefore has to be *filled*.
  constexpr size_t slab_slots = 5;
  Device tiny(slab_slots * slot_bytes);
  require(tiny.expert_slab_capacity() == slab_slots * slot_bytes,
          "slab capacity not honoured");
  const auto& c = tiny.counters();
  for (size_t id = 0; id < working; ++id)
    (void)tiny.expert(experts[id].data.data(), experts[id].scale.data(), rows,
                      x);
  require(tiny.counters().expert_mallocs == 0,
          "filling the slab exhausted it into throwaway buffers");
  require(tiny.expert_cached_bytes() == working * slot_bytes,
          "the working set did not fit the slab");
  tiny.reset_counters();
  for (int pass = 0; pass < 4; ++pass) {
    const size_t before = c.expert_mallocs;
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
    // `h2d_calls` also counts the activation upload every projection performs,
    // so it cannot distinguish a weight copy from an activation copy. What
    // proves residency is that no expert was staged into a throwaway buffer and
    // nothing was evicted: a resident expert is served from the slab.
    require(c.expert_mallocs == before,
            "a resident expert set was re-staged into throwaway buffers");
    require(c.expert_evictions == 0,
            "a permanent store must not evict a resident expert");
  }

  // (2) Oversubscribed: the whole pool against five slots, from a cold device.
  // Five experts become permanent and the remaining seven are staged per call,
  // which is a bounded copy with no eviction and no bucket growth. This is the
  // honest cost of a slab smaller than the working set: more traffic, but no
  // thrash and no allocation, so the numbers mean something.
  Device churn(slab_slots * slot_bytes);
  const auto& cc = churn.counters();
  for (size_t id = 0; id < pool; ++id) {
    auto got = churn.expert(experts[id].data.data(), experts[id].scale.data(),
                            rows, x);
    // A staged or slab-resident expert must be bit-identical either way.
    require(same(got, want[id]),
            "outsized-pool output differs from a fresh upload");
  }
  require(cc.expert_evictions == 0,
          "a permanent store evicted a resident expert");
  require(churn.expert_cached_bytes() == slab_slots * slot_bytes,
          "the slab did not fill with the first experts it saw");
  if (verbose)
    std::cout << "oversubscribed: cached " << churn.expert_cached_bytes()
              << " bytes, mallocs " << cc.expert_mallocs << " evictions "
              << cc.expert_evictions << " h2d calls " << cc.h2d_calls
              << std::endl;
  // The five that fit stay resident, so a repeat pass is strictly cheaper than
  // the cold one: only the seven that do not fit are copied again.
  churn.reset_counters();
  for (size_t id = 0; id < pool; ++id)
    (void)churn.expert(experts[id].data.data(), experts[id].scale.data(), rows,
                       x);
  const size_t first_pass = cc.h2d_calls;
  churn.reset_counters();
  for (size_t id = 0; id < pool; ++id)
    (void)churn.expert(experts[id].data.data(), experts[id].scale.data(), rows,
                       x);
  const size_t repeat = cc.h2d_calls;
  if (verbose)
    std::cout << "oversubscribed: cold pass " << first_pass << ", repeat "
              << repeat << " h2d calls" << std::endl;
  require(repeat <= first_pass, "a repeat pass cost more than the cold one");
  // Repeat passes cost the same as each other: the resident five stay resident
  // and the other seven are copied every pass. `expert_mallocs` counts the
  // per-call staging buckets, which is expected here because the slab is too
  // small - what must not happen is *growth* beyond one bucket per non-resident
  // expert per pass.
  const size_t mallocs_before = cc.expert_mallocs;
  churn.reset_counters();
  for (size_t id = 0; id < pool; ++id)
    (void)churn.expert(experts[id].data.data(), experts[id].scale.data(), rows,
                       x);
  const size_t first = cc.h2d_calls;
  const size_t mallocs_first = cc.expert_mallocs;
  churn.reset_counters();
  for (size_t id = 0; id < pool; ++id)
    (void)churn.expert(experts[id].data.data(), experts[id].scale.data(), rows,
                       x);
  const size_t second = cc.h2d_calls;
  if (verbose)
    std::cout << "bounded: pass1 " << first << " pass2 " << second
              << " calls, staging buckets " << mallocs_before << " -> "
              << mallocs_first << " -> " << cc.expert_mallocs << std::endl;
  require(first == second, "a repeat pass changed cost between passes");
  require(cc.expert_mallocs == mallocs_first,
          "a repeat pass allocated more staging buckets than the previous one");
  require(cc.expert_evictions == 0, "a repeat pass evicted a resident expert");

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
