#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>

#include "engine.hpp"
using namespace nano;
void require(bool v) {
  if (!v)
    throw std::runtime_error("numeric contract failed");
}
int main(int argc, char** argv) {
  // All 256 possible packed byte pairs. Compare the GPU dot with explicit E2M1
  // values.
  constexpr float table[] = {0, .5,  1,  1.5,  2,  3,  4,  6,
                             0, -.5, -1, -1.5, -2, -3, -4, -6};
  std::vector<uint8_t> data(256 * 16), scale(256, 128);
  Vec input(32);
  input[0] = 1;
  input[1] = 2;
  for (int i = 0; i < 256; i++)
    data[i * 16] = i;
  Device gpu(1u << 20);
  auto y = gpu.expert(data.data(), scale.data(), 256, input);
  for (int i = 0; i < 256; ++i)
    require(y[i] == 2 * (table[i % 16] + 2 * table[i / 16]));
  Vec keys(2049);
  keys.back() = 1;
  auto ids = best(keys, 2048);
  require(ids.size() == 2048 && ids.front() == 2048 && ids.back() == 2046);
  require(fp8(500) == 448 && fp8(1.0625) == 1 && fp8(-1.1875) == -1.25);
  std::cout << "packed MXFP4 and ranking checks passed\n";
  if (argc == 1)
    return 0;
  Tokenizer tok(argv[1]);
  Engine engine(argv[1]);
  // Independently decode all nibbles in a real matrix and test group strides.
  auto& w = engine.weights.at("layers.5.experts.0.w1.weight");
  auto& scales = engine.weights.at("layers.5.experts.0.w1.weight_scale");
  Vec probe(768);
  for (int i = 0; i < 768; i++)
    probe[i] = (i % 7) - 3;
  auto pred = gpu.expert(w.ptr, scales.ptr, 4096, probe);
  for (size_t row = 0; row < 4096; row++) {
    double sum = 0;
    for (size_t k = 0; k < 768; k++) {
      auto index = row * 768 + k;
      auto raw = std::to_integer<unsigned>(w.ptr[index / 2]);
      auto exponent = std::to_integer<int>(scales.ptr[index / 32]) - 127;
      sum +=
          std::ldexp(double(table[(raw >> (4 * (index % 2))) & 15]), exponent) *
          probe[k];
    }
    require(std::abs(pred[row] - sum) < 1e-5 * (1 + std::abs(sum)));
  }
  std::cout << "audited " << engine.weights.tensors.size()
            << " tensors; real expert matched CPU\n"
            << std::flush;
  State state(8192);
  // Real indexer and attention weights, controlled synthetic history. All
  // historical index scores tie at zero. Positive output weight on the last
  // key can only evict the last historical row. Ensure no future row leaks.
  Vec x(dim);
  for (size_t i = 0; i < dim; ++i)
    x[i] = float(int(i % 13) - 6) / 7;
  state.p->position = 2048;
  auto before = engine.sparse(state, 0, "layers.5.attention.", x);
  auto& future = state.rows[2049].layers[0];
  std::fill_n(future.scale, 5, 1.f);
  for (auto& values : future.data)
    std::fill_n(values, 128, 0x78);
  auto after = engine.sparse(state, 0, "layers.5.attention.", x);
  require(before == after && before.size() == dim);
  require(std::all_of(before.begin(), before.end(),
                      [](float v) { return std::isfinite(v); }));
  // The first tied key is always selected. A change to its V must be visible.
  auto& visible = state.rows[0].layers[0];
  visible.scale[2] = 1.f;
  std::fill_n(visible.data[2], 128, 0x78);
  require(before != engine.sparse(state, 0, "layers.5.attention.", x));
  state.p->position = 0;
  std::cout << "sparse 2049-row future mask passed\n";
  if (argc == 5 && std::string_view(argv[2]) == "--trace") {
    std::ifstream history(argv[3]);
    Ids tokens;
    uint32_t id;
    while (history >> id) {
      require(id < vocab);
      tokens.push_back(id);
    }
    require(history.eof() && tokens.size() >= 2 && tokens.size() <= 8193);
    std::ofstream output(argv[4], std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    for (size_t i = 0; i + 1 < tokens.size(); i++) {
      engine.step(state, tokens[i], {});
      auto row = engine.logits(state);
      require(row.size() == vocab);
      output.write(reinterpret_cast<const char*>(row.data()),
                   row.size() * sizeof(float));
    }
    output.close();
    return 0;
  }
  Ids prompt = tok.prompt(
      gufo::ext::ChatRequest{{{gufo::ext::ChatRole::kUser, "What is 2+2?"}}});
  if (argc > 2) {
    prompt.clear();
    for (int i = 2; i < argc; i++)
      prompt.push_back(std::stoul(argv[i]));
  }
  for (auto id : prompt)
    engine.step(state, id, {});
  for (int i = 0; i < (argc > 2 ? 1 : 24); ++i) {
    auto logits = engine.logits(state);
    require(std::all_of(logits.begin(), logits.end(),
                        [](float x) { return std::isfinite(x); }));
    auto k = best(logits, 5);
    if (argc > 2) {
      std::ofstream f("logits.f32", std::ios::binary);
      f.write((char*)logits.data(), logits.size() * 4);
      for (auto id : k)
        std::cout << id << ":" << logits[id] << " ";
      break;
    }
    std::cout << tok.piece(k.front()) << std::flush;
    if (k.front() == 2)
      break;
    engine.step(state, k.front(), {});
  }
  std::cout << "\n";
}
