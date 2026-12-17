// Phase breakdown: times each engine component per decode token so the
// bandwidth gap is attributed with measurements, not guesses.
//
// Usage: nemochonk_phases MODEL_DIR
#include <chrono>
#include <iostream>

#include "engine.hpp"
using namespace nano;
namespace gch = std::chrono;

template<class F>
double time_ms(int reps, F&& f) {
  f();  // warm
  const auto t0 = gch::steady_clock::now();
  for (int i = 0; i < reps; i++)
    f();
  const auto t1 = gch::steady_clock::now();
  return gch::duration<double, std::milli>(t1 - t0).count() / reps;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: phases MODEL\n";
    return 2;
  }
  Engine engine(argv[1]);
  State state(8192);
  GDP gdp{};
  const Vec x(dim, 0.01f);
  const Vec shortcut(dim, 0.01f);
  // Populate a few KV rows so sparse() has realistic selected history.
  state.p->position = 64;
  for (size_t i = 0; i < 64; i++) {
    for (auto& kv : state.rows[i].layers)
      for (int j = 0; j < 5; j++) {
        kv.scale[j] = 1.f;
        for (int b = 0; b < 128; b++)
          kv.data[j][b] = uint8_t((i + b) % 251);
      }
  }
  auto& w = engine.weights;
  const double head_ms = time_ms(20, [&] { engine.logits(state); });
  const double dense_ms =
      time_ms(50, [&] { engine.project("layers.0.attention.wq", x); });
  auto& e1 = w.at("layers.5.experts.0.w1.weight");
  auto& e1s = w.at("layers.5.experts.0.w1.weight_scale");
  const Vec x768(768, 0.01f);
  const double expert_ms = time_ms(
      50, [&] { engine.gpu.expert(e1.ptr, e1s.ptr, int(e1.rows), x768); });
  const double gdp_ms =
      time_ms(20, [&] { engine.gdp(gdp, "layers.0.attention.", x, 8); });
  const double sparse_ms =
      time_ms(20, [&] { engine.sparse(state, 0, "layers.5.attention.", x); });
  const double moe_ms =
      time_ms(20, [&] { engine.moe("layers.5.", x, shortcut); });
  std::cout
      << "per-call ms (weights warm):\n"
      << "  head logits (1.61 GB):   " << head_ms << "\n"
      << "  one dense wq (18 MB):    " << dense_ms << "\n"
      << "  one expert w1 (1.6 MB):  " << expert_ms << "\n"
      << "  one GDP layer:           " << gdp_ms << "\n"
      << "  one sparse layer@64:     " << sparse_ms << "\n"
      << "  one MoE layer:           " << moe_ms << "\n"
      << "token estimate: 32*gdp + 8*sparse + 28*moe + 4*dense_ffn + head\n"
      << "  = "
      << (32 * gdp_ms + 8 * sparse_ms + 28 * moe_ms + 4 * dense_ms + head_ms)
      << " ms (dense_ffn approximated by one wq)\n";
  return 0;
}
