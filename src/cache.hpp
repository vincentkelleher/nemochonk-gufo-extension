#pragma once
#include <gufo/ext/adapter.hpp>
#include <mutex>

#include "engine.hpp"
namespace nano {
namespace c = gufo::cache;
struct Slot final : c::Slot {
  State state;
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
