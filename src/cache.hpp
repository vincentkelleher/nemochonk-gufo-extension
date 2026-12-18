#pragma once
#include <gufo/ext/adapter.hpp>
#include <mutex>

#include "engine.hpp"
namespace nano {
namespace c = gufo::cache;
struct Slot final : c::Slot {
  State state;
  // Preallocated rollback copy for `Runner::run`. A decode step must be able to
  // discard a half-applied token, and the old code allocated and freed a fresh
  // 28.4 MiB `Private` for every token just to have somewhere to retreat to.
  // One buffer, reused, keeps the allocator off the per-token path.
  std::unique_ptr<Private> rollback = std::make_unique<Private>();
  c::MutationGuard& guard;
  bool restoring = false, failed = false;
  size_t expected = 0;
  std::mutex mutex;
  std::vector<std::pair<size_t, size_t>> parts;
  std::vector<uint8_t> loaded;
  Slot(size_t cap, c::MutationGuard& g) : state(cap), guard(g) {}
  ~Slot() override { guard.BeforeRelease({0}, 0, state.rows.size()); }
  bool IsValid() const noexcept override { return !restoring && !failed; }
};
std::unique_ptr<c::Adapter> adapter(size_t);
}  // namespace nano
