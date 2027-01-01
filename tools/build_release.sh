#!/bin/bash
# Builds the files for a release into build/release: Linux and Windows programs that need nothing
# installed, for any 64-bit processor with AVX2 (Intel since 2013, AMD since 2015), and a program
# for 64-bit ARM phones with Android 7 or later.
#   tools/build_release.sh linux|windows|android
# windows needs MinGW-w64 with POSIX threads (Ubuntu: g++-mingw-w64-x86-64-posix). MINGW_ROOT is
# its folder if it is only unpacked, not installed. BENCH is the node count the programs must reach.
# android needs the Android NDK: ANDROID_NDK is its folder. The benchmark runs in an emulator, QEMU
# (qemu-aarch64-static by default), from a statically linked twin of the program, as the emulator
# has no Android system to link to.
# JOBS=n limits how many compilers run at once.
set -e
cd "$(dirname "$0")/.."
system=${1:?linux, windows or android}
jobs=${JOBS:-$(nproc)}
value() { sed -n "s/.*$1\[\] = \"\(.*\)\";/\1/p" src/version.h; }
name="$(value kEngineName | tr 'A-Z ' 'a-z-')-$(value kEngineVersion)-$system-$([ "$system" = android ] && echo arm64 || echo avx2)"
folder=build/release/$system
out=build/release/$name
flags=(-DCMAKE_BUILD_TYPE=Release -DAURORA_MARCH_NATIVE=OFF -DAURORA_ARCH=x86-64-v3 -DCMAKE_EXE_LINKER_FLAGS=-static)
if [ "$system" = windows ]; then
  # Without a profile: the benchmark would have to write it from Windows.
  flags+=(-DCMAKE_SYSTEM_NAME=Windows -DCMAKE_CXX_COMPILER=${MINGW_ROOT:+$MINGW_ROOT/usr/bin/}x86_64-w64-mingw32-g++-posix)
  out=$out.exe
  program=.exe
elif [ "$system" = android ]; then
  flags=(-DCMAKE_BUILD_TYPE=Release -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DANDROID_STL=c++_static
         -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK:?the folder of the Android NDK}/build/cmake/android.toolchain.cmake")
fi
configure() { cmake -S . -B "$folder" "${flags[@]}" "$@" > /dev/null; }
build() { cmake --build "$folder" -j"$jobs" --target "$@" > "$folder/build.log" || { tail -30 "$folder/build.log"; exit 1; }; }
run=()
[ "$system" = android ] && run=("${QEMU:-qemu-aarch64-static}")
nodes() { "${run[@]}" "$folder/bench$program" 11 | tr -d '\r' | tail -1; }

if [ "$system" = linux ]; then
  configure -DAURORA_ENABLE_LTO=OFF -DAURORA_PROFILE=generate
  find "$folder" -name '*.gcda' -delete
  build bench
  before=$(nodes)
  configure -DAURORA_ENABLE_LTO=ON -DAURORA_PROFILE=use
else
  configure -DAURORA_ENABLE_LTO=ON
fi
if [ "$system" = android ]; then
  configure -DAURORA_ENABLE_LTO=ON -DCMAKE_EXE_LINKER_FLAGS=-static
  build bench
  after=$(nodes)
  configure -DAURORA_ENABLE_LTO=ON -DCMAKE_EXE_LINKER_FLAGS=
  build uci
else
  build bench uci
  after=$(nodes)
fi
expected=${BENCH:-${before%% *}}
if [ -n "$expected" ] && [ "${after%% *}" != "$expected" ]; then
  echo "This build searched ${after%% *} nodes, not $expected: do not release it." >&2
  exit 1
fi
cp "$folder/uci$program" "$out"
if [ "$system" = android ]; then
  "$ANDROID_NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip "$out"
else
  strip "$out" 2>/dev/null || true
fi
echo "$out: $after"
