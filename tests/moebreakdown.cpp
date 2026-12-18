// Per-MoE-layer breakdown: where do the 4.76 ms actually go?
//
// The phase split says one MoE layer costs 4.762 ms, of which the routed
// experts are ~2.08 ms (20 packed projections through the staging path). That
// leaves ~2.68 ms for five dense projections (`gate`,
// `routed_expert_down_proj`, `routed_expert_up_proj`, `shared_experts.w1`,
// `shared_experts.w2`) plus host work — and at measured bandwidth those five
// shapes should total ~0.29 ms. This attributes the residue instead of guessing
// at it.
//
// Usage: nemochonk_moebreakdown MODEL_DIR
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

#include "engine.hpp"

using namespace nano;
namespace gch = std::chrono;

namespace {
double median_us(int reps, const std::function<void()>& f) {
  f();
  std::vector<double> v;
  v.reserve(reps);
  for (int i = 0; i < reps; i++) {
    const auto t0 = gch::steady_clock::now();
    f();
    const auto t1 = gch::steady_clock::now();
    v.push_back(gch::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: nemochonk_moebreakdown MODEL\n";
    return 2;
  }
  Engine engine(argv[1]);
  const std::string p = "layers.5.";
  // Real activations from the model's own dimensions.
  Vec shortcut(dim), x(dim), mix(768);
  for (size_t i = 0; i < dim; i++) {
    shortcut[i] = float(int(i % 31) - 15) / 17.f;
    x[i] = float(int(i % 23) - 11) / 13.f;
  }
  for (size_t i = 0; i < mix.size(); i++)
    mix[i] = float(int(i % 19) - 9) / 11.f;

  struct Item {
    const char* name;
    size_t rows, cols;
  };
  // Shapes from the pinned checkpoint (rows x input width).
  const Item items[] = {
      {"gate", 512, 3072},
      {"routed_expert_down_proj", 768, 3072},
      {"routed_expert_up_proj", 3072, 768},
      {"shared_experts.w1", 4096, 3072},
      {"shared_experts.w2", 3072, 4096},
  };
  const int reps = 40;
  std::printf("%-26s %11s %9s %10s %10s %9s\n", "projection", "rows x cols",
              "MiB", "us/call", "GB/s", "rounded");
  Vec wide(4096);
  for (size_t i = 0; i < wide.size(); i++)
    wide[i] = float(int(i % 29) - 14) / 15.f;
  double total = 0, total_bytes = 0;
  for (const auto& it : items) {
    const std::string name = p + it.name;
    // `project` applies the engine's own rules (scale lookup + BF16 rounding).
    const auto& t = engine.weights.at(name + ".weight");
    const bool rounded = name != "output" && !name.ends_with(".gate");
    // Input width is the weight's column count: 768 for the up projection,
    // 4096 for shared w2, 3072 for the rest.
    const auto& in = t.cols == 768 ? mix : t.cols == 4096 ? wide : shortcut;
    const double us = median_us(reps, [&] { (void)engine.project(name, in); });
    const double mib = double(it.rows) * it.cols * 2 / (1 << 20);
    total += us;
    total_bytes += mib;
    std::printf("%-26s %5zu x %5zu %9.2f %10.2f %10.1f %9s\n", it.name, it.rows,
                t.cols, mib, us, mib / 1024.0 / (us / 1e6),
                rounded ? "yes" : "no");
  }
  // Host work the layer also pays: activation on the shared 4096 path,
  // activation on the routed 12288 path, and the 768-norm.
  const auto& shared1 = engine.weights.at(p + "shared_experts.w1.weight");
  Vec hidden(4096, 0.01f);
  const double act_us = median_us(reps, [&] {
    Vec h = hidden;
    for (auto& v : h) {
      float a = 16 * std::tanh(std::max(0.f, v) / 16);
      v = a * a;
    }
  });
  std::printf("\n%-26s %11s %9s %10.2f\n", "shared activation 4096", "", "",
              act_us);
  std::printf("%-26s %11s %9s %10.2f %10s %9.2f\n", "", "", "", total,
              "TOTAL us", total);
  std::printf(
      "dense projections per MoE layer: %.3f ms, %.1f GiB/s aggregate\n",
      total / 1000.0, total_bytes / 1024.0 / (total / 1e6));
  std::printf("x28 layers = %.1f ms/token\n", total / 1000.0 * 28);
  std::printf("measured MoE layer (phases) = 4.762 ms -> %.1f ms/token total\n",
              4.762 * 28);
  (void)shared1;
  return 0;
}
