#pragma once
#include <filesystem>
#include <gufo/ext/text.hpp>
#include <stdexcept>
#include <unordered_map>

namespace nano {
using Path = std::filesystem::path;
using Ids = std::vector<uint32_t>;
using Vec = std::vector<float>;
inline constexpr std::string_view pattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
struct Block {
  size_t mixer;
  char kind, ffn;
};
std::vector<Block> compile(std::string_view);
bool probe(std::string_view root);
std::string checked(const Path&, size_t, std::string_view);
struct Tensor {
  const std::byte* ptr;
  size_t bytes, rows, cols;
};
struct Weights {
  std::vector<std::shared_ptr<void>> mappings;
  std::unordered_map<std::string, Tensor> tensors;
  explicit Weights(const Path&);
  const Tensor& at(const std::string& name) const;
};
inline constexpr std::string_view callMarker = "<|nano_call|>";
gufo::ext::ToolDialect toolDialect();
class Tokenizer {
  std::vector<std::string> pieces;
  std::unordered_map<std::string, uint32_t> ranks;
  std::shared_ptr<void> regex;

public:
  explicit Tokenizer(const Path&);
  Ids encode(std::string_view) const;
  Ids prompt(const gufo::ext::ChatRequest&) const;
  std::string decode(std::span<const uint32_t>) const;
  const std::string& piece(uint32_t id) const { return pieces.at(id); }
};
}  // namespace nano
