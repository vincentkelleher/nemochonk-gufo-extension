// Where the 2.9-4.8 ms of a MoE layer actually goes, with grouped experts on.
//
// The phase harness prices a layer at ~2.89 ms with `grouped_experts` off (its
// default). With grouping on, the 20 expert projections become one `gpu.routed`
// call, so the remainder is: router, the latent down-projection, the routed
// up-projection, the shared experts, the 768 RMS norm, and the host-side
// activation/quantize steps between them.
//
// This times each piece the engine actually calls, in order, on the real
// weights, so the next port targets the right one.
//
// Usage: nemochonk_moeprofile MODEL_DIR
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

#include "engine.hpp"

using namespace nano;
namespace gch = std::chrono;

namespace {
volatile double sink = 0;
template<class F>
double ms_median(int reps, F&& f) {
  f();
  std::vector<double> v;
  v.reserve(reps);
  for (int i = 0; i < reps; i++) {
    const auto t0 = gch::steady_clock::now();
    f();
    const auto t1 = gch::steady_clock::now();
    v.push_back(gch::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: nemochonk_moeprofile MODEL\n";
    return 2;
  }
  Engine engine(argv[1]);
  engine.grouped_experts = true;
  const std::string p = "layers.5.";
  const int reps = 20;

  Vec x(dim), shortcut(dim);
  for (size_t i = 0; i < dim; i++) {
    x[i] = float(int(i % 29) - 14) / 17.f;
    shortcut[i] = float(int(i % 23) - 11) / 13.f;
  }

  // 1. Router over the shortcut.
  const double router =
      ms_median(reps, [&] { sink += engine.project(p + "gate", shortcut)[0]; });
  // 2. Latent down-projection (768 wide out).
  const double down = ms_median(reps, [&] {
    sink += engine.project(p + "routed_expert_down_proj", shortcut)[0];
  });
  // 3. The routed up-projection back to 3072.
  Vec mix(768, 0.01f);
  const double up = ms_median(reps, [&] {
    sink += engine.project(p + "routed_expert_up_proj", mix)[0];
  });
  // 4. Shared expert pair.
  const double shared1 = ms_median(
      reps, [&] { sink += engine.project(p + "shared_experts.w1", x)[0]; });
  Vec hidden(4096, 0.01f);
  const double shared2 = ms_median(reps, [&] {
    sink += engine.project(p + "shared_experts.w2", hidden)[0];
  });

  // 5. The grouped expert core, on ten real expert pairs.
  //    Router ids for a plausible selection: the ten highest bias entries.
  ExpertPairs pairs{};
  for (size_t rank = 0; rank < pairs.size(); rank++) {
    const std::string e = p + "experts." + std::to_string(rank) + ".";
    const auto& w1 = engine.weights.at(e + "w1.weight");
    const auto& s1 = engine.weights.at(e + "w1.weight_scale");
    const auto& w2 = engine.weights.at(e + "w2.weight");
    const auto& s2 = engine.weights.at(e + "w2.weight_scale");
    pairs[rank] = {w1.ptr, s1.ptr, w2.ptr, s2.ptr};
  }
  Vec downq(768, 0.01f);
  const double experts =
      ms_median(reps, [&] { sink += engine.gpu.routed(pairs, downq)[0]; });

  // 6. Host work between projections: the routed activation at the hidden
  //    width, and the 768-wide norm the layer also pays.
  Vec act(4096, 0.5f);
  const double activate = ms_median(reps, [&] {
    for (auto& v : act) {
      // Same shape as Engine::activate: bf16 of a clamped squared tanh.
      const float a = 16 * std::tanh(std::max(0.f, v) / 16);
      const float sq = a * a;
      uint32_t u;
      std::memcpy(&u, &sq, 4);
      u = (u + 32767 + ((u >> 16) & 1)) & 0xffff0000u;
      float out;
      std::memcpy(&out, &u, 4);
      v = out;
    }
    sink += act[0];
  });
  Vec normed(768, 0.1f);
  const double norm768 = ms_median(reps, [&] {
    float ss = 0;
    for (auto v : normed)
      ss += v * v;
    sink += ss;
  });

  const double total =
      router + down + up + shared1 + shared2 + experts + activate + norm768;
  std::printf("%-28s %8s\n", "MoE component", "ms");
  std::printf("%-28s %8.3f\n", "router (gate 512x3072)", router);
  std::printf("%-28s %8.3f\n", "routed down 768x3072", down);
  std::printf("%-28s %8.3f\n", "routed up 3072x768", up);
  std::printf("%-28s %8.3f\n", "shared w1 4096x3072", shared1);
  std::printf("%-28s %8.3f\n", "shared w2 3072x4096", shared2);
  std::printf("%-28s %8.3f\n", "10 experts grouped", experts);
  std::printf("%-28s %8.3f\n", "host activate 4096", activate);
  std::printf("%-28s %8.3f\n", "host norm 768", norm768);
  std::printf("%-28s %8.3f\n", "SUM", total);
  std::printf("%-28s %8.3f\n", "x28 layers", total * 28);
  std::printf("\nprojections only: %.3f ms  (%.3f ms/token over 28)\n",
              router + down + up + shared1 + shared2,
              (router + down + up + shared1 + shared2) * 28);
  std::printf("experts only    : %.3f ms  (%.3f ms/token over 28)\n", experts,
              experts * 28);
  std::printf("sink %.6f\n", double(sink));
  return 0;
}
