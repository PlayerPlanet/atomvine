cmake_minimum_required(VERSION 3.15)
project(sink4_cpp LANGUAGES CXX)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(sink4_cpp src/module.cpp)

target_compile_features(sink4_cpp PRIVATE cxx_std_17)

if(MSVC)
  target_compile_options(sink4_cpp PRIVATE /O2 /arch:AVX2)
else()
  target_compile_options(sink4_cpp PRIVATE -O3 -march=x86-64-v3)
endif()

install(TARGETS sink4_cpp LIBRARY DESTINATION .)
