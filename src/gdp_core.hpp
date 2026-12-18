// Host-visible declaration for the GDP recurrence device kernel implemented
// in src/gdp_core.hip. The engine does not use this yet; it is the parity
// gate for the Phase 3 device-resident-GDP-state design.
#pragma once
#include <memory>

#include "device.hpp"
namespace nano {
// Runs the Householder recurrence for one GDP layer on the device. `retain`,
// `sigbeta` and `siggate` must be computed on the HOST with std::exp/sigmoid
// exactly as Engine::gdp_rest does; the kernel performs no transcendental.
// `matrix_dev` is a device allocation of 24*64*128 floats owned by the
// caller; it is updated in place.
struct GdpCoreDeviceImpl;
class GdpCoreDevice {
public:
  GdpCoreDevice();
  ~GdpCoreDevice();
  GdpCoreDevice(const GdpCoreDevice&) = delete;
  GdpCoreDevice& operator=(const GdpCoreDevice&) = delete;
  Vec run(const Vec& q, const Vec& k, const Vec& v, const Vec& gate,
          const Vec& retain, const Vec& sigbeta, const Vec& siggate,
          void* matrix_dev);

private:
  GdpCoreDeviceImpl* impl;
};
}  // namespace nano
