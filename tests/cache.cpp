#include "cache.hpp"

#include <cstring>
using namespace nano;
struct Guard : c::MutationGuard {
  int resets = 0;
  void BeforeOverwrite(c::ComponentId, c::Rows, c::Rows) override {}
  void BeforeRelease(c::ComponentId, c::Rows, c::Rows) noexcept override {}
  void AfterReset() noexcept override { ++resets; }
};
struct Stream : c::Stream {
  c::TransferResult Synchronize() noexcept override {
    return c::TransferResult::kSucceeded;
  }
};
int main() {
  Guard g;
  Stream s;
  auto a = adapter(5);
  auto slot = a->CreateSlot(g);
  auto& view = dynamic_cast<Slot&>(*slot);
  view.state.p->position = 2;
  view.state.p->gdp[17].matrix[3][2][0] = 42;
  view.state.rows[1].layers[7].scale[4] = 13;
  auto pos = a->Positions(view);
  std::vector<std::byte> bytes(sizeof(Private)), rows(2 * sizeof(Row));
  auto done = [](c::Completion op) {
    if (op.Wait() != c::TransferResult::kSucceeded)
      throw std::runtime_error("copy failed");
  };
  done(a->CapturePrivate(view, {1}, bytes, s));
  done(a->CopyRowsOut(view, {0}, 0, 2, rows, s));
  if (!a->Invalidate(view) || g.resets != 1)
    return 1;
  a->BeginRestore(view, pos);
  done(a->LoadPrivatePiece(view, {1}, 1, std::span(bytes).subspan(1), s));
  done(a->CopyRowsIn(view, {0}, 0, 2, rows, s));
  if (a->Validate(view, pos) || view.IsValid())
    return 2;
  if (!a->Invalidate(view))
    return 3;
  a->BeginRestore(view, pos);
  done(a->LoadPrivatePiece(view, {1}, 1, std::span(bytes).subspan(1), s));
  done(a->LoadPrivatePiece(view, {1}, 0, std::span(bytes).first(1), s));
  done(a->CopyRowsIn(view, {0}, 0, 2, rows, s));
  if (!a->Validate(view, pos) || !view.IsValid() ||
      std::memcmp(view.state.p.get(), bytes.data(), bytes.size()) ||
      std::memcmp(view.state.rows.data(), rows.data(), rows.size()))
    return 4;
}
