#include "cache.hpp"

#include <algorithm>
#include <cstring>
namespace nano {
namespace {
using Pos = std::span<const c::ComponentPosition>;
struct Done final : c::CompletionSignal {
  bool Ready() const noexcept override { return true; }
  c::TransferResult Wait() noexcept override {
    return c::TransferResult::kSucceeded;
  }
};
c::Completion done() {
  return c::Completion(std::make_unique<Done>());
}
void require(bool cond) {
  if (!cond)
    throw std::invalid_argument("invalid NemoChonk state transfer");
}
bool matches(Pos p, size_t n) {
  return p.size() == 2 && p[0].id.value + p[1].id.value == 1 &&
         p[0].id.value <= 1 && p[1].id.value <= 1 && p[0].valid_rows == n &&
         p[1].valid_rows == n;
}
class Adapter final : public c::Adapter {
  size_t cap;
  std::array<c::ComponentDescriptor, 2> parts{
      {{{0}, 1, c::ComponentKind::kAppendRows, sizeof(Row), 64, 0},
       {{1}, 1, c::ComponentKind::kPrivateState, 0, 0, sizeof(Private)}}};

public:
  explicit Adapter(size_t n) : cap(n) {}
  std::vector<c::BackingClass> BackingPlan(size_t ram) const override {
    size_t pages = ram > (4 << 20) ? ((ram - (4 << 20)) / 10 * 9) / 66560 : 0;
    if (!pages)
      return {};
    return {{65536, pages, 4096 + pages * 1024}};
  }
  c::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = true};
  }
  std::span<const c::ComponentDescriptor> Components() const override {
    return parts;
  }
  c::Identity CompatibilityIdentity() const override {
    auto id = "nano-9cd610c3f4de49ebdaed5ca745acee74757713d6-ar-v1-" +
              std::to_string(cap);
    return {id.begin(), id.end()};
  }
  std::unique_ptr<c::Slot> CreateSlot(c::MutationGuard& g) override {
    return std::make_unique<Slot>(cap, g);
  }
  std::vector<c::ComponentPosition> Positions(
      const c::Slot& slot) const override {
    require(slot.IsValid());
    auto n = dynamic_cast<const Slot&>(slot).state.p->position;
    return {{{0}, n}, {{1}, n}};
  }
  std::vector<c::Rows> PlanPrefill(const c::Slot&, c::Rows first,
                                   c::Rows end) const override {
    require(first <= end && end <= cap);
    std::vector<c::Rows> result;
    while (first < end) {
      first = std::min(first + 8, end);
      result.push_back(first);
    }
    return result;
  }
  void BeginRestore(c::Slot& v, Pos p) override {
    auto& s = dynamic_cast<Slot&>(v);
    require(s.IsValid() && p.size() == 2 && matches(p, p[0].valid_rows) &&
            p[0].valid_rows <= cap);
    s.loaded.assign(p[0].valid_rows, 0);
    s.parts.clear();
    s.expected = p[0].valid_rows;
    s.guard.BeforeOverwrite({0}, 0, cap);
    // Rows are about to be overwritten from the cache, so any staged
    // layer-major copy belongs to a different history now.
    s.state.reset_staging();
    s.restoring = true;
  }
  c::Completion CapturePrivate(const c::Slot& v, c::ComponentId i,
                               std::span<std::byte> b,
                               c::Stream& stream) override {
    require(b.size() == sizeof(Private));
    return CapturePrivatePiece(v, i, 0, b, stream);
  }
  c::Completion CapturePrivatePiece(const c::Slot& v, c::ComponentId i,
                                    size_t off, std::span<std::byte> b,
                                    c::Stream&) override {
    require(v.IsValid() && i.value == 1 && off <= sizeof(Private) &&
            b.size() <= sizeof(Private) - off);
    auto& s = dynamic_cast<const Slot&>(v);
    std::memcpy(b.data(),
                reinterpret_cast<const std::byte*>(s.state.p.get()) + off,
                b.size());
    return done();
  }
  c::Completion CopyRowsOut(const c::Slot& v, c::ComponentId i, c::Rows lo,
                            c::Rows hi, std::span<std::byte> b,
                            c::Stream&) override {
    auto& s = dynamic_cast<const Slot&>(v);
    require(v.IsValid() && i.value == 0 && lo < hi &&
            hi <= s.state.p->position && b.size() == (hi - lo) * sizeof(Row));
    std::memcpy(b.data(), s.state.rows.data() + lo, b.size());
    return done();
  }
  c::Completion CopyRowsIn(c::Slot& v, c::ComponentId i, c::Rows lo, c::Rows hi,
                           std::span<const std::byte> b, c::Stream&) override {
    auto& s = dynamic_cast<Slot&>(v);
    std::lock_guard lock(s.mutex);
    try {
      require(s.restoring && !s.failed && i.value == 0 && lo < hi &&
              hi <= s.expected && b.size() == (hi - lo) * sizeof(Row));
      std::memcpy(s.state.rows.data() + lo, b.data(), b.size());
      std::fill(s.loaded.begin() + lo, s.loaded.begin() + hi, 1);
      return done();
    } catch (...) {
      s.failed = true;
      throw;
    }
  }
  c::Completion LoadPrivate(c::Slot& v, c::ComponentId i,
                            std::span<const std::byte> b,
                            c::Stream& stream) override {
    return LoadPrivatePiece(
        v, i, b.size() == sizeof(Private) ? 0 : sizeof(Private) + 1, b, stream);
  }
  c::Completion LoadPrivatePiece(c::Slot& v, c::ComponentId i, size_t off,
                                 std::span<const std::byte> b,
                                 c::Stream&) override {
    auto& s = dynamic_cast<Slot&>(v);
    std::lock_guard lock(s.mutex);
    try {
      require(s.restoring && !s.failed && i.value == 1 &&
              off <= sizeof(Private) && b.size() <= sizeof(Private) - off);
      std::memcpy(reinterpret_cast<std::byte*>(s.state.p.get()) + off, b.data(),
                  b.size());
      s.parts.emplace_back(off, off + b.size());
      return done();
    } catch (...) {
      s.failed = true;
      throw;
    }
  }
  bool Validate(c::Slot& v, Pos p) override {
    auto& s = dynamic_cast<Slot&>(v);
    if (!s.restoring)
      throw std::logic_error("not restoring");
    std::sort(s.parts.begin(), s.parts.end());
    size_t end = 0;
    for (auto [a, b] : s.parts) {
      if (a > end)
        break;
      end = std::max(end, b);
    }
    if (s.failed || !matches(p, s.expected) || end != sizeof(Private) ||
        s.state.p->position != s.expected ||
        std::find(s.loaded.begin(), s.loaded.end(), 0) != s.loaded.end()) {
      s.failed = true;
      return false;
    }
    s.restoring = false;
    return true;
  }
  bool Invalidate(c::Slot& v) noexcept override {
    auto& s = static_cast<Slot&>(v);
    s.guard.BeforeRelease({0}, 0, cap);
    std::memset(s.state.p.get(), 0, sizeof(Private));
    s.state.reset_staging();
    s.failed = s.restoring = false;
    s.guard.AfterReset();
    return true;
  }
};
}  // namespace
std::unique_ptr<c::Adapter> adapter(size_t n) {
  return std::make_unique<Adapter>(n);
}
}  // namespace nano
