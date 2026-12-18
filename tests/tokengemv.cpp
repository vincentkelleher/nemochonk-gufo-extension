// Is a multi-token GEMV grouping bit-identical to per-token GEMVs?
//
// Phase 5's central change is reading each weight once for a group of prompt
// tokens. That reorders the loop nest, so the gate is exact: for T tokens and
// the same matrix, every one of the T outputs must equal the single-token
// result bit for bit. Anything less means the group changed the arithmetic and
// the speedup is meaningless.
//
// Usage: nemochonk_tokengemv MODEL
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "device.hpp"
#include "nano.hpp"

using namespace nano;

namespace {
bool same(const Vec& a, const Vec& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: nemochonk_tokengemv MODEL\n");
    return 2;
  }
  Weights w(argv[1]);
  Device dev;

  // Exercise a dense projection and a wide one, at several token counts
  // including sizes that do not divide the group.
  struct Case {
    const char* name;
    int tokens;
  };
  const Case cases[] = {{"wq", 1}, {"wq", 2}, {"wq", 3}, {"wq", 5},
                        {"wq", 8}, {"wk", 2}, {"wk", 8}, {"wv", 5}};

  const int cols = 3072;
  int failures = 0;
  for (const auto& c : cases) {
    const std::string base = std::string("layers.0.attention.") + c.name;
    const auto& t = w.at(base + ".weight");
    if (t.cols != cols) {
      std::printf("%s: unexpected cols %zu\n", c.name, t.cols);
      failures++;
      continue;
    }
    // Distinct activation per token so a cross-token mix-up cannot pass.
    std::vector<Vec> xs;
    for (int j = 0; j < c.tokens; j++) {
      Vec x(cols);
      for (int i = 0; i < cols; i++)
        x[i] = float((i * 7 + j * 13) % 29 - 14) / 8.f;
      xs.push_back(std::move(x));
    }
    // Reference: one token at a time.
    std::vector<Vec> want;
    for (int j = 0; j < c.tokens; j++)
      want.push_back(dev.dense(t.ptr, nullptr, int(t.rows), xs[j]));
    // Grouped: one call for all of them.
    auto got = dev.dense_tokens(t.ptr, nullptr, int(t.rows), xs);
    if (got.size() != want.size()) {
      std::printf("%s x%d: got %zu results, want %zu -> FAIL\n", c.name,
                  c.tokens, got.size(), want.size());
      failures++;
      continue;
    }
    bool ok = true;
    for (size_t j = 0; j < want.size(); j++)
      ok = ok && same(got[j], want[j]);
    std::printf("%s x%d: %s\n", c.name, c.tokens,
                ok ? "bit-identical" : "FAIL");
    if (!ok)
      failures++;
  }
  if (failures) {
    std::printf("FAIL: %d case(s) differ\n", failures);
    return 1;
  }
  std::printf("all grouped GEMVs bit-identical to per-token\n");
  return 0;
}
