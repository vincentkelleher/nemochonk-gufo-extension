// Host-visible declaration for the GDP recurrence device kernel implemented
// in src/gdp_core.hip.
//
// The kernel is bit-identical to Engine::gdp_rest's head loop (proven by
// `nemochonk_gdpcore`: every transcendental is computed on the HOST and
// uploaded as plain floats; the kernel performs only sequential FMAs plus
// one correctly-rounded division, and -ffp-contract=off makes those exact
// on both sides).
#pragma once
#include "device.hpp"
namespace nano {
struct GdpCoreDeviceImpl;

// Runs the Householder recurrence for one GDP layer on the device, with a
// full state round trip per call: the 24x64x128 matrix is uploaded, updated
// by the kernel, and downloaded back to `host_matrix`, so the host `Private`
// stays the single authority (Gufo cache capture, runner rollback, tests
// that copy state directly all see the same bytes). The round trip costs
// ~0.12 ms/layer against the 0.46 ms/layer host recurrence it replaces;
// device-resident mirrors are a later optimisation behind this same seam.
//
// `q` (3072) and `k` (9216) must already be unit-normalized per 128-block
// exactly as the host path does; `retain` (24), `sigbeta` (72) and `siggate`
// (1536) must be computed on the HOST with std::exp/sigmoid. The kernel
// performs no transcendental.
//
// Returns the 1536 pre-norm outputs, or an empty vector on any device
// failure — the caller must then run the host recurrence instead.
class GdpCoreDevice {
public:
  GdpCoreDevice();
  ~GdpCoreDevice();
  GdpCoreDevice(const GdpCoreDevice&) = delete;
  GdpCoreDevice& operator=(const GdpCoreDevice&) = delete;
  Vec run(const Vec& q, const Vec& k, const Vec& v, const Vec& gate,
          const Vec& retain, const Vec& sigbeta, const Vec& siggate,
          float* host_matrix);

private:
  GdpCoreDeviceImpl* impl;
};
}  // namespace nano
