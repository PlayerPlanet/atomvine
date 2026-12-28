cmake_minimum_required(VERSION 3.18)
project(sink4_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(sink4_cpp src/module.cpp)

if(MSVC)
  target_compile_options(sink4_cpp PRIVATE /O2 /arch:AVX2 /fp:precise /EHsc /bigobj)
else()
  target_compile_options(sink4_cpp PRIVATE -O3 -march=x86-64-v3 -fno-math-errno)
endif()

install(TARGETS sink4_cpp LIBRARY DESTINATION .)
