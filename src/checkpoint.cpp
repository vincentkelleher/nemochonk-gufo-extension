#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <fstream>
#include <future>
#include <gufo/ext/json.hpp>
#include <gufo/ext/safetensors.hpp>
#include <gufo/ext/sha256.hpp>

#include "nano.hpp"
namespace nano {
namespace {
constexpr auto params =
    "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297";
constexpr auto index_name = "consolidated.safetensors.index.json";
struct Layout {
  size_t index_bytes;
  const char* index_sha;
  std::array<size_t, 4> lengths;
  std::array<const char*, 4> sha;
};
constexpr Layout original{
    5169469,
    "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c",
    {19998636842ULL, 19978548978ULL, 19998712196ULL, 3314684526ULL},
    {"f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e",
     "6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e",
     "c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5",
     "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54"}};
// tools/balance.py leaves shards one and three byte-identical.
constexpr Layout balanced{
    4804282,
    "c1733e3efef3dd36fe3e077aab2fa982fdbd7c40830295076627252a836cdd11",
    {original.lengths[0], 11646590540ULL, original.lengths[2], 11646621500ULL},
    {original.sha[0],
     "2b565639abd795209633d0cda3fbadd8ca6c55aa737d542ddc3dcb67ae3f7930",
     original.sha[2],
     "71a143d4085572350493b1cd6976c38db3f3760604a6e090d3cf402464c8257d"}};
const Layout& layout(const Path& root) {
  const auto n = file_size(root / index_name);
  if (n == original.index_bytes)
    return original;
  if (n == balanced.index_bytes)
    return balanced;
  throw std::runtime_error("unknown Nano index size");
}
std::string shard(size_t i) {
  return "consolidated-0000" + std::to_string(i + 1) + "-of-00004.safetensors";
}
}  // namespace
std::vector<Block> compile(std::string_view p) {
  std::vector<Block> b;
  for (size_t i = 0; i < p.size(); ++i) {
    char c = p[i];
    if (c == 'M' || c == '*')
      b.push_back({i, c, 0});
    else if ((c == 'E' || c == '-') && !b.empty() && !b.back().ffn)
      b.back().ffn = c;
    else
      throw std::invalid_argument("invalid sublayer at " + std::to_string(i));
  }
  if (b.empty())
    throw std::invalid_argument("empty schedule");
  return b;
}
std::string checked(const Path& p, size_t size, std::string_view hash) {
  if (!is_regular_file(p) || file_size(p) != size)
    throw std::runtime_error("unexpected size: " + p.string());
  std::string data(size, '\0');
  std::ifstream f(p, std::ios::binary);
  if (!f.read(data.data(), size) ||
      gufo::crypto::Sha256Hex(
          {reinterpret_cast<const uint8_t*>(data.data()), size}) != hash)
    throw std::runtime_error("NemoChonk revision mismatch: " + p.string());
  return data;
}
bool probe(std::string_view root) {
  try {
    Path p(root);
    if (!is_directory(p) || !is_regular_file(p / index_name) ||
        !is_regular_file(p / "tekken.json"))
      return false;
    auto cfg = gufo::json::parse(checked(p / "params.json", 3908, params));
    if (cfg.member_str("hybrid_layer_pattern") != pattern)
      return false;
    const auto& lengths = layout(p).lengths;
    for (size_t i = 0; i < 4; i++)
      if (!is_regular_file(p / shard(i)) ||
          file_size(p / shard(i)) != lengths[i])
        return false;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}
Weights::Weights(const Path& root) {
  if (!probe(root.string()))
    throw std::runtime_error(
        "expected complete Nano preview at revision 9cd610c3");
  const auto& spec = layout(root);
  const auto& lengths = spec.lengths;
  const auto& sha = spec.sha;
  const auto index = gufo::json::parse(
      checked(root / index_name, spec.index_bytes, spec.index_sha));
  std::unordered_map<std::string, std::string> files;
  for (auto& [key, v] : index.find("weight_map")->members())
    files.emplace(key, v.str());

  // Verify and parse the four shards concurrently. Each task streams its own
  // shard from whichever disk backs it, so shards placed on the primary and
  // secondary disks are read in parallel instead of one after another. The
  // SHA-256 pass is the dominant cost and is single-threaded per shard; four
  // shards in flight use four cores and both devices at once.
  struct Shard {
    std::shared_ptr<void> map;
    std::vector<std::pair<std::string, Tensor>> tensors;
    size_t total = 0;
  };
  std::array<std::future<Shard>, 4> futures;
  for (size_t i = 0; i < 4; i++) {
    futures[i] = std::async(std::launch::async, [&, i] {
      Shard s;
      auto name = shard(i);
      auto path = root / name;
      size_t len = lengths[i];
      int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
      struct stat st{};
      if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) ||
          size_t(st.st_size) != len) {
        if (fd >= 0)
          close(fd);
        throw std::runtime_error("failed to open " + name);
      }
      auto ptr = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
      close(fd);
      if (ptr == MAP_FAILED)
        throw std::runtime_error("cannot map " + name);
      s.map = std::shared_ptr<void>(ptr, [len](void* v) { munmap(v, len); });
      auto bytes = static_cast<const std::byte*>(ptr);
      auto h = gufo::safetensors::Parse({bytes, len});
      madvise(ptr, len, MADV_SEQUENTIAL);
      gufo::crypto::Sha256Hasher digest;
      for (size_t off = 0; off < len; off += 1 << 24)
        digest.Update({reinterpret_cast<const uint8_t*>(bytes + off),
                       std::min(len - off, size_t(1 << 24))});
      if (digest.FinishHex() != sha[i])
        throw std::runtime_error("SHA-256 mismatch: " + name);
      madvise(ptr, len, MADV_NORMAL);
      for (auto& t : h.tensors) {
        if (t.shape.empty())
          throw std::runtime_error("bad shard binding: " + t.name);
        Tensor v{bytes + h.payload_offset + t.begin, t.end - t.begin,
                 t.shape[0], t.shape.size() == 1 ? 1 : t.shape[1]};
        s.tensors.emplace_back(t.name, std::move(v));
        s.total += s.tensors.back().second.bytes;
      }
      return s;
    });
  }
  size_t total = 0;
  for (size_t i = 0; i < 4; i++) {
    auto name = shard(i);
    auto s = futures[i].get();  // rethrows a verification failure
    mappings.push_back(std::move(s.map));
    for (auto& [tname, v] : s.tensors) {
      if (files.at(tname) != name)
        throw std::runtime_error("bad shard binding: " + tname);
      if (!tensors.emplace(tname, std::move(v)).second)
        throw std::runtime_error("duplicate tensor: " + tname);
    }
  }
  for (auto& [name, v] : tensors)
    total += v.bytes;
  if (tensors.size() != 60861 || files.size() != tensors.size() ||
      total != 63283851710ULL)
    throw std::runtime_error("incomplete inventory");
}
const Tensor& Weights::at(const std::string& n) const {
  auto it = tensors.find(n);
  if (it == tensors.end())
    throw std::runtime_error("missing tensor " + n);
  return it->second;
}
}  // namespace nano
