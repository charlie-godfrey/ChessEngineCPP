cmake_minimum_required(VERSION 3.20)

project(Aurora LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(AURORA_ENABLE_LTO "Enable link-time optimization" OFF)
set(AURORA_PROFILE "" CACHE STRING
    "Profile-guided build with GCC: generate, then use, in one build folder; see tools/build_fast.sh")
set_property(CACHE AURORA_PROFILE PROPERTY STRINGS "" generate use)
option(AURORA_TUNE "Offer the search parameters as UCI options" OFF)
set(AURORA_NNUE_ACC_DIM 1024 CACHE STRING "Width of each side of the NNUE network")
set(AURORA_NNUE_KING_ZONES 12 CACHE STRING "King zones of the NNUE network: 8, 12, 32, or 3 as in earlier networks")
set(AURORA_NNUE_THREAT_DIM 512 CACHE STRING "Units of the NNUE network that the threat inputs reach; 0 leaves them out")
set(AURORA_NETWORK ${CMAKE_CURRENT_SOURCE_DIR}/networks/aurora.nnue CACHE FILEPATH
    "Network built into the engine; must match the three values above")
option(AURORA_MARCH_NATIVE "Enable -march=native (GCC/Clang)" OFF)
set(AURORA_ARCH "" CACHE STRING "Processor to build for with GCC or Clang, as x86-64-v3 for any with AVX2; empty for the default")

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  add_compile_options("$<$<CONFIG:Release>:-O3;-DNDEBUG>")
elseif(MSVC)
  add_compile_options("$<$<CONFIG:Release>:/O2;/DNDEBUG>")
endif()

if(AURORA_MARCH_NATIVE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  add_compile_options(-march=native)
elseif(AURORA_ARCH AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  add_compile_options(-march=${AURORA_ARCH})
endif()
if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # GCC keeps the stack on Windows aligned to 16 bytes only, yet uses AVX instructions that
  # need 32 (GCC bug 54412). The assembler turns those into ones that do not care.
  add_compile_options(-Wa,-muse-unaligned-vector-move)
endif()

if(AURORA_ENABLE_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT aurora_ipo_supported OUTPUT aurora_ipo_error)
  if(aurora_ipo_supported)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
  else()
    message(WARNING "LTO requested but not supported: ${aurora_ipo_error}")
  endif()
endif()

find_package(Threads REQUIRED)

# The engine refuses a network of another shape when it starts, and then plays without one.
# Only a warning, as tools for networks still to be trained are built this way too.
file(READ ${AURORA_NETWORK} AURORA_HEADER OFFSET 8 LIMIT 12 HEX)
if(AURORA_HEADER MATCHES "^(..)......(..)(..)....(..)(..)....$")
  math(EXPR AURORA_FILE_VERSION "0x${CMAKE_MATCH_1}")
  math(EXPR AURORA_FILE_ZONES "0x${CMAKE_MATCH_3}${CMAKE_MATCH_2} / 768")
  math(EXPR AURORA_FILE_WIDTH "0x${CMAKE_MATCH_5}${CMAKE_MATCH_4}")
  if(NOT AURORA_FILE_ZONES EQUAL AURORA_NNUE_KING_ZONES OR NOT AURORA_FILE_WIDTH EQUAL AURORA_NNUE_ACC_DIM
     OR (AURORA_FILE_VERSION GREATER 8 AND AURORA_NNUE_THREAT_DIM EQUAL 0)
     OR (AURORA_FILE_VERSION LESS 9 AND AURORA_NNUE_THREAT_DIM GREATER 0))
    message(WARNING "${AURORA_NETWORK} is ${AURORA_FILE_WIDTH} wide with ${AURORA_FILE_ZONES} king zones "
            "(version ${AURORA_FILE_VERSION}), but this build is for ${AURORA_NNUE_ACC_DIM} wide, "
            "${AURORA_NNUE_KING_ZONES} zones and ${AURORA_NNUE_THREAT_DIM} threat units. The engine will play "
            "WITHOUT its network. Delete CMakeCache.txt, or set the AURORA_NNUE_ options to match.")
  endif()
endif()

# The default network is compiled into the engine.
set(AURORA_NETWORK_SOURCE ${CMAKE_CURRENT_BINARY_DIR}/default_network.cpp)
set(AURORA_INCBIN OFF)
if((CMAKE_SYSTEM_NAME STREQUAL "Linux" OR ANDROID OR MINGW) AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  set(AURORA_INCBIN ON)
endif()
add_custom_command(
  OUTPUT ${AURORA_NETWORK_SOURCE}
  COMMAND ${CMAKE_COMMAND} -DINPUT=${AURORA_NETWORK} -DOUTPUT=${AURORA_NETWORK_SOURCE}
          -DINCBIN=${AURORA_INCBIN} -DWINDOWS=${WIN32}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed.cmake
  DEPENDS ${AURORA_NETWORK} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed.cmake
  VERBATIM
)

add_library(aurora_engine
  ${AURORA_NETWORK_SOURCE}
  src/nnue.cpp
  src/params.cpp
  src/types.cpp
  src/bitboard.cpp
  src/attacks.cpp
  src/magic.cpp
  src/position.cpp
  src/movegen.cpp
  src/makemove.cpp
  src/zobrist.cpp
  src/evaluate.cpp
  src/transposition.cpp
  src/perft.cpp
  src/uci.cpp
  src/search.cpp
  src/play.cpp
)

target_include_directories(aurora_engine PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(aurora_engine PUBLIC Threads::Threads)
target_compile_definitions(aurora_engine PUBLIC AURORA_NNUE_ACC_DIM=${AURORA_NNUE_ACC_DIM}
                           AURORA_NNUE_KING_ZONES=${AURORA_NNUE_KING_ZONES}
                           AURORA_NNUE_THREAT_DIM=${AURORA_NNUE_THREAT_DIM})
if(AURORA_TUNE)
  target_compile_definitions(aurora_engine PRIVATE AURORA_TUNE)
endif()
# The compiler arranges the code by how often each part really runs. The profile is kept
# next to the object files, so both steps must use the same build folder.
if(AURORA_PROFILE)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "AURORA_PROFILE needs GCC")
  elseif(AURORA_PROFILE STREQUAL "generate")
    target_compile_options(aurora_engine PRIVATE -fprofile-generate -fprofile-update=atomic)
    target_link_options(aurora_engine PUBLIC -fprofile-generate)
  elseif(AURORA_PROFILE STREQUAL "use")
    # Code the benchmark never reached is still optimised for speed, not for size.
    target_compile_options(aurora_engine PRIVATE -fprofile-use -fprofile-partial-training -Wno-missing-profile)
  else()
    message(FATAL_ERROR "AURORA_PROFILE is generate or use, not ${AURORA_PROFILE}")
  endif()
endif()

add_executable(aurora_cli src/aurora_cli.cpp)
target_link_libraries(aurora_cli PRIVATE aurora_engine)

add_executable(perft src/perft_main.cpp)
target_link_libraries(perft PRIVATE aurora_engine)

add_executable(bench src/bench_main.cpp)
target_link_libraries(bench PRIVATE aurora_engine)

add_executable(uci src/uci_main.cpp)
target_link_libraries(uci PRIVATE aurora_engine)

add_executable(tuner tools/tuner.cpp)
target_link_libraries(tuner PRIVATE aurora_engine)

add_executable(spsa tools/spsa.cpp)
target_link_libraries(spsa PRIVATE aurora_engine)

if(UNIX)
  add_executable(sprt tools/sprt.cpp)
  target_link_libraries(sprt PRIVATE aurora_engine)
endif()

add_executable(nnue_sample tools/nnue/sample.cpp)
target_link_libraries(nnue_sample PRIVATE aurora_engine)

add_executable(nnue_train tools/nnue/train.cpp)
target_link_libraries(nnue_train PRIVATE aurora_engine)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  # Training is only ever run where it was built, and is several times faster this way.
  # Not -ffast-math: its approximate square root returns NaN for denormal numbers,
  # which Adam's averages decay to in a long run.
  target_compile_options(nnue_train PRIVATE
    -march=native -fno-math-errno -fno-trapping-math -fno-signed-zeros -fassociative-math)
endif()

add_executable(aurora_tests tests/perft_tests.cpp)
target_link_libraries(aurora_tests PRIVATE aurora_engine)

add_executable(aurora_bb_tests tests/bitboard_tests.cpp)
target_link_libraries(aurora_bb_tests PRIVATE aurora_engine)

add_executable(aurora_attacks_tests tests/attacks_tests.cpp)
target_link_libraries(aurora_attacks_tests PRIVATE aurora_engine)

add_executable(aurora_position_tests tests/position_tests.cpp)
target_link_libraries(aurora_position_tests PRIVATE aurora_engine)

add_executable(aurora_move_tests tests/move_tests.cpp)
target_link_libraries(aurora_move_tests PRIVATE aurora_engine)

add_executable(aurora_magic_tests tests/magic_tests.cpp)
target_link_libraries(aurora_magic_tests PRIVATE aurora_engine)

add_executable(aurora_movegen_tests tests/movegen_tests.cpp)
target_link_libraries(aurora_movegen_tests PRIVATE aurora_engine)

add_executable(aurora_legal_tests tests/legal_move_tests.cpp)
target_link_libraries(aurora_legal_tests PRIVATE aurora_engine)

add_executable(aurora_zobrist_tests tests/zobrist_tests.cpp)
target_link_libraries(aurora_zobrist_tests PRIVATE aurora_engine)

add_executable(aurora_search_tests tests/search_tests.cpp)
target_link_libraries(aurora_search_tests PRIVATE aurora_engine)

add_executable(aurora_eval_tests tests/eval_tests.cpp)
target_link_libraries(aurora_eval_tests PRIVATE aurora_engine)
target_include_directories(aurora_eval_tests PRIVATE tools/nnue)

add_executable(aurora_uci_tests tests/uci_tests.cpp)
target_link_libraries(aurora_uci_tests PRIVATE aurora_engine)

enable_testing()
add_test(NAME aurora_tests COMMAND aurora_tests)
add_test(NAME aurora_bb_tests COMMAND aurora_bb_tests)
add_test(NAME aurora_attacks_tests COMMAND aurora_attacks_tests)
add_test(NAME aurora_position_tests COMMAND aurora_position_tests)
add_test(NAME aurora_move_tests COMMAND aurora_move_tests)
add_test(NAME aurora_magic_tests COMMAND aurora_magic_tests)
add_test(NAME aurora_movegen_tests COMMAND aurora_movegen_tests)
add_test(NAME aurora_legal_tests COMMAND aurora_legal_tests)
add_test(NAME aurora_zobrist_tests COMMAND aurora_zobrist_tests)
add_test(NAME aurora_search_tests COMMAND aurora_search_tests)
add_test(NAME aurora_eval_tests COMMAND aurora_eval_tests)
add_test(NAME aurora_uci_tests COMMAND aurora_uci_tests)
