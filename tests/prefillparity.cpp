// Does a tile equal the same tokens stepped one at a time?
//
// Phase 5's whole premise is that a prompt can be advanced as a tile. Any such
// change reorders work, so the gate is that `prefill(ids)` and N calls to
// `step` produce identical state: same private bytes, same every KV row, same
// frontier. Splits are exercised at several sizes because a tile boundary is
// exactly where an off-by-one would hide.
//
// Usage: nemochonk_prefillparity MODEL
#include <cstdio>
#include <cstring>
#include <vector>

#include "engine.hpp"
using namespace nano;

namespace {
bool same_bytes(const void* a, const void* b, size_t n) {
  return std::memcmp(a, b, n) == 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: nemochonk_prefillparity MODEL\n");
    return 2;
  }
  Engine e(argv[1]);
  // A small expert slab keeps this test fast; residency is not what it checks.
  e.grouped_experts = true;
  e.gpu_attention = true;

  const std::vector<uint32_t> prompt{1,    36,   3745,  69242, 1322, 7435,
                                     1719, 1449, 1557,  1418,  2358, 23665,
                                     37,   3,    14603, 1460,  1032};

  // Reference: one token at a time.
  State ref(prompt.size() + 4);
  for (auto id : prompt)
    e.step(ref, id, {});

  int failures = 0;
  // Tile widths 1, 2, 3, 4, 7, 16 and a width that does not divide the prompt.
  for (size_t width : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(7),
                       size_t(16), size_t(5)}) {
    State st(prompt.size() + 4);
    for (size_t off = 0; off < prompt.size(); off += width) {
      auto n = std::min(width, prompt.size() - off);
      e.prefill(st, std::span<const uint32_t>(prompt).subspan(off, n), {});
    }
    const bool pos_ok = st.p->position == ref.p->position;
    const bool priv_ok = same_bytes(st.p.get(), ref.p.get(), sizeof(Private));
    const bool rows_ok = same_bytes(st.rows.data(), ref.rows.data(),
                                    prompt.size() * sizeof(Row));
    const bool ok = pos_ok && priv_ok && rows_ok;
    std::printf("width %2zu: position %s, private %s, %zu rows %s -> %s\n",
                width, pos_ok ? "ok" : "MISMATCH", priv_ok ? "ok" : "MISMATCH",
                prompt.size(), rows_ok ? "ok" : "MISMATCH",
                ok ? "pass" : "FAIL");
    if (!ok)
      failures++;
  }
  if (failures) {
    std::printf("FAIL: %d tile width(s) differ from per-token execution\n",
                failures);
    return 1;
  }
  std::printf("all tile widths bit-identical to per-token execution\n");
  return 0;
}
