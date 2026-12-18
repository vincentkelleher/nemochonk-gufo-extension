gufo_extension_target(NAME gufo_nemochonk
  SOURCES src/extension.cpp src/checkpoint.cpp src/tokenizer.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core PkgConfig::libpcre2-8)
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
if(TARGET gufo_nemochonk_hip)
  gufo_extension_hip_sources(gufo_nemochonk_hip SOURCES src/gemv.hip OPTIONS -O3)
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
gufo_extension_target(NAME nemochonk_bwbench SOURCES tests/bwbench.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
gufo_extension_target(NAME nemochonk_phases SOURCES tests/phases.cpp
  LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" DESTINATION share/licenses/gufo/extensions/nemochonk_nano)
