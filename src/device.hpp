#pragma once
#include <cstdint>
#include <memory>
#include <vector>
namespace nano {
using Vec = std::vector<float>;
struct Device {
  struct Storage;
  std::unique_ptr<Storage> buffers;
  Device();
  ~Device();
  Vec dense(const void* bf, const float* scale, int rows, const Vec& x);
  Vec expert(const void* packed, const void* scale, int rows, const Vec& x);
  size_t resident() const;
};
}  // namespace nano
