# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cudaq_pulse.backends._walk_native: the native code that reads a scheduled
# program for a backend, an extension module of its own that Python loads
# when a program first imports it (WalkNative.cpp). Its sources are outside
# core/mlir, so the main extension's build stamp, and the main extension
# itself, are what they are without it. It is built as the main extension
# is: the same API, free-threaded declaration and exports. It sits in
# the backends package: neither `import cudaq_pulse` nor
# `import cudaq_pulse.backends` lists that folder or loads the module.
set(_walk_free_threaded "")
if(CUDAQ_PULSE_FREE_THREADED)
  set(_walk_free_threaded FREE_THREADED)
endif()
set(_walk_nostrip)
if(CUDAQ_PULSE_KEEP_SYMBOLS)
  set(_walk_nostrip NOSTRIP)
endif()
nanobind_add_module(
  _walk_native
  NB_STATIC
  STABLE_ABI
  ${_walk_free_threaded}
  ${_walk_nostrip}
  WalkNative.cpp
  ProgramTree.cpp
  ProgramTreeCoupled.cpp
  # The dialects of the main extension's shared context.
  "${CUDAQ_PULSE_SOURCE_DIR}/core/mlir/bindings/ContextDialects.cpp"
)
target_include_directories(_walk_native PRIVATE
  "${CUDAQ_PULSE_SOURCE_DIR}/core/mlir/bindings")
add_dependencies(_walk_native CudaqPulseDialectSourceInc)
target_link_libraries(_walk_native PRIVATE
  CudaqPulsePulse
  CudaqPulseClassical
  CudaqPulseQOp
  CudaqPulseSimulation
  MLIRArithDialect
  MLIRBytecodeWriter
  MLIRFuncDialect
  MLIRParser
  MLIRPass
  MLIRSCFDialect
  MLIRUBDialect
  MLIRComplexDialect
)

set(_walk_dir "${CMAKE_BINARY_DIR}/python/cudaq_pulse/backends")
set_target_properties(_walk_native PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${_walk_dir}"
)

# Export only PyInit__walk_native, as the main extension exports only its
# own (core/mlir/bindings/CMakeLists.txt says why).
string(REPLACE "-Wl,-flat_namespace -Wl,-undefined -Wl,dynamic_lookup" ""
  CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS}")
if(APPLE)
  target_link_options(_walk_native PRIVATE
    "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/exports.darwin.txt")
else()
  target_link_options(_walk_native PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.linux.map"
    "LINKER:--exclude-libs,ALL")
endif()
set_property(TARGET _walk_native APPEND PROPERTY LINK_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/exports.darwin.txt"
  "${CMAKE_CURRENT_SOURCE_DIR}/exports.linux.map")

nanobind_add_stub(
  _walk_native_stub
  MODULE _walk_native
  OUTPUT "${_walk_dir}/_walk_native.pyi"
  PYTHON_PATH "${_walk_dir}"
  DEPENDS _walk_native
)

install(
  TARGETS _walk_native
  LIBRARY DESTINATION cudaq_pulse/backends
  COMPONENT CudaqPulse
)
install(
  FILES "${_walk_dir}/_walk_native.pyi"
  DESTINATION cudaq_pulse/backends
  COMPONENT CudaqPulse
)
