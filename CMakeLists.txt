cmake_minimum_required(VERSION 3.20...3.31)
if(NOT SKBUILD_PROJECT_VERSION)
  set(SKBUILD_PROJECT_VERSION 0.0.0)  # plain CMake build of the C++ core
endif()
project(atomvine LANGUAGES CXX VERSION ${SKBUILD_PROJECT_VERSION})

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---- core library ----------------------------------------------------------------------
add_library(atomvine_core STATIC
  cpp/src/dispatch.cpp
  cpp/src/kernels_generic.cpp
  cpp/src/hfunc.cpp
  cpp/src/pair.cpp
  cpp/src/sink4.cpp
  cpp/src/atomshs.cpp
  cpp/src/stats.cpp
  cpp/src/vine.cpp
  cpp/src/sample.cpp)
target_include_directories(atomvine_core PUBLIC cpp/include)
if(MSVC)
  target_compile_definitions(atomvine_core PUBLIC _USE_MATH_DEFINES)
  target_compile_options(atomvine_core PRIVATE /O2 /fp:precise)
else()
  target_compile_options(atomvine_core PRIVATE -O3)
endif()

# AVX2/FMA kernels are compiled separately and chosen at run time, so wheels still run
# on x86-64 CPUs without AVX2.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$" AND NOT EMSCRIPTEN)
  target_sources(atomvine_core PRIVATE cpp/src/kernels_avx2.cpp cpp/src/table_avx2.cpp)
  target_compile_definitions(atomvine_core PRIVATE ATOMVINE_HAVE_AVX2)
  if(MSVC)
    set_source_files_properties(cpp/src/kernels_avx2.cpp cpp/src/table_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(cpp/src/kernels_avx2.cpp cpp/src/table_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()

find_package(Threads)
if(Threads_FOUND)
  target_link_libraries(atomvine_core PUBLIC Threads::Threads)
else()
  target_compile_definitions(atomvine_core PUBLIC ATOMVINE_NO_THREADS)
endif()

# ---- Python extension (built by scikit-build-core) ----------------------------------------
if(SKBUILD)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core NB_STATIC src/atomvine/_core.cpp)
  target_link_libraries(_core PRIVATE atomvine_core)
  install(TARGETS _core LIBRARY DESTINATION atomvine)
endif()

# ---- C++ tests (optional) ----------------------------------------------------------------
option(ATOMVINE_BUILD_TESTS "Build the C++ smoke test" OFF)
if(ATOMVINE_BUILD_TESTS)
  add_executable(atomvine_smoke cpp/tests/smoke.cpp)
  target_link_libraries(atomvine_smoke PRIVATE atomvine_core)
  add_executable(atomvine_sink4_smoke cpp/tests/sink4_smoke.cpp)
  target_link_libraries(atomvine_sink4_smoke PRIVATE atomvine_core)
  enable_testing()
  add_test(NAME smoke COMMAND atomvine_smoke)
  add_test(NAME sink4_smoke COMMAND atomvine_sink4_smoke)
endif()
