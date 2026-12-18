# Host optimization level for the scalar hotspot.
#
# The engine's hotspot is the GDP recurrence: 128-wide dots and rank-1 updates
# running at 7.6 GFLOP/s, roughly 1/60th of one core, because RelWithDebInfo is
# -O2 -g. Measured on this box, the same unmodified C++ at -O3 goes 7.69 ->
# 9.75 GFLOP/s (1.27x) and stays numerically identical.
#
# -march=native is NOT what helps here: measured at 1.00x on this loop, because
# -O2 already refuses to vectorise a strict FP reduction and naming the target
# does not change that. -O3 does restructure the loop and is the whole win.
#
# Opt-in via -DNEMOCHONK_OPT3=ON. The hand-written intrinsics path is faster
# again (~4x) but reorders the reduction and drifts 2.3e-3, which is a separate
# numerical-fidelity decision and is not enabled by this flag.
option(NEMOCHONK_OPT3 "Build nemochonk_nano host paths at -O3 for the scalar recurrence" ON)

gufo_extension_target(NAME gufo_nemochonk
  SOURCES src/extension.cpp src/checkpoint.cpp src/tokenizer.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core PkgConfig::libpcre2-8)
if(TARGET gufo_nemochonk AND NEMOCHONK_OPT3 AND NOT MSVC)
  target_compile_options(gufo_nemochonk PRIVATE -O3)
endif()
if(TARGET gufo_nemochonk)
  target_include_directories(gufo_nemochonk PUBLIC ${GUFO_EXTENSION_BUILD_ROOT}/src)
endif()
gufo_extension_target(NAME nemochonk_host_test SOURCES tests/host.cpp
  LINK_LIBRARIES gufo_nemochonk gufo_ext_runtime gufo_ext_core)
if(TARGET nemochonk_host_test)
  add_test(NAME nemochonk.host COMMAND nemochonk_host_test)
  set_tests_properties(nemochonk.host PROPERTIES LABELS "cpu;nemochonk")
endif()
gufo_extension_target(NAME gufo_nemochonk_hip
  SOURCES src/engine.cpp src/runner.cpp src/cache.cpp
  LINK_LIBRARIES gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
if(TARGET gufo_nemochonk_hip AND NEMOCHONK_OPT3 AND NOT MSVC)
  # Host language only: the device objects are compiled for gfx1151 separately
  # and must not receive the host optimization level.
  target_compile_options(gufo_nemochonk_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)
endif()
if(TARGET gufo_nemochonk_hip)
  # -ffp-contract=off matches the host build, which the extension's CMake sets
  # globally. Without it the device compiler fuses `a += v * w` into an FMA and
  # the indexer scores diverge by one ulp (7.6e-6 = 2^-17) from the host, so a
  # kernel that ought to be bit-identical is not.
  gufo_extension_hip_sources(gufo_nemochonk_hip SOURCES src/gemv.hip
    src/gdp_core.hip OPTIONS -O3 -ffp-contract=off)
endif()
gufo_extension_target(NAME nemochonk_forward_test SOURCES tests/forward.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
if(TARGET nemochonk_forward_test)
  add_test(NAME nemochonk.ops COMMAND nemochonk_forward_test)
  set_tests_properties(nemochonk.ops PROPERTIES LABELS "gpu;nemochonk")
endif()
gufo_extension_target(NAME nemochonk_cache_test SOURCES tests/cache.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
if(TARGET nemochonk_cache_test)
  add_test(NAME nemochonk.cache COMMAND nemochonk_cache_test)
  set_tests_properties(nemochonk.cache PROPERTIES LABELS "gpu;nemochonk")
endif()
gufo_extension_target(NAME nemochonk_routed_test SOURCES tests/routed.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
if(TARGET nemochonk_routed_test)
  add_test(NAME nemochonk.routed COMMAND nemochonk_routed_test)
  set_tests_properties(nemochonk.routed PROPERTIES LABELS "gpu;nemochonk")
endif()
gufo_extension_target(NAME nemochonk_gdpcore SOURCES tests/gdpcore.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_callsweep SOURCES tests/callsweep.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_cpubench SOURCES tests/cpubench.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_expertio SOURCES tests/expertio.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_expertconv SOURCES tests/expertconv.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_moebreakdown SOURCES tests/moebreakdown.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_h2dprobe SOURCES tests/h2dprobe.cpp
  LINK_LIBRARIES gufo_ext_hip)
gufo_extension_target(NAME nemochonk_moeinternals SOURCES tests/moeinternals.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_gdpbreakdown SOURCES tests/gdpbreakdown.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_recurrence SOURCES tests/recurrence.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_longctx SOURCES tests/longctx.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_dequant SOURCES tests/dequant.cpp
  LINK_LIBRARIES gufo_ext_hip)
gufo_extension_target(NAME nemochonk_sparseinner SOURCES tests/sparseinner.cpp
  LINK_LIBRARIES gufo_ext_hip)
gufo_extension_target(NAME nemochonk_attention SOURCES tests/attention.cpp
  LINK_LIBRARIES gufo_ext_hip)
gufo_extension_target(NAME nemochonk_residency_test SOURCES tests/residency.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
if(TARGET nemochonk_residency_test)
  add_test(NAME nemochonk.residency COMMAND nemochonk_residency_test)
  set_tests_properties(nemochonk.residency PROPERTIES LABELS "gpu;nemochonk")
endif()
gufo_extension_target(NAME nemochonk_attnparity SOURCES tests/attnparity.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_quantattn SOURCES tests/quantattn.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_indexer SOURCES tests/indexer.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_moeprofile SOURCES tests/moeprofile.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_e2e SOURCES tests/e2e.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_stepcost SOURCES tests/stepcost.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_median SOURCES tests/median.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_prefill SOURCES tests/prefill.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_prefillparity SOURCES tests/prefillparity.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_tokengemv SOURCES tests/tokengemv.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_vecgemv SOURCES tests/vecgemv.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_bwbench SOURCES tests/bwbench.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_phases SOURCES tests/phases.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" DESTINATION share/licenses/gufo/extensions/nemochonk_nano)
