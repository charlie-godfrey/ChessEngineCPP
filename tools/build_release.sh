#!/bin/bash
# Builds the files for a release into build/release: Linux and Windows programs that need nothing
# installed, for any 64-bit processor with AVX2 (Intel since 2013, AMD since 2015).
#   tools/build_release.sh linux|windows
# windows needs MinGW-w64 with POSIX threads (Ubuntu: g++-mingw-w64-x86-64-posix). MINGW_ROOT is
# its folder if it is only unpacked, not installed. BENCH is the node count the programs must reach.
# JOBS=n limits how many compilers run at once.
set -e
cd "$(dirname "$0")/.."
system=${1:?linux or windows}
jobs=${JOBS:-$(nproc)}
value() { sed -n "s/.*$1\[\] = \"\(.*\)\";/\1/p" src/version.h; }
name="$(value kEngineName | tr 'A-Z ' 'a-z-')-$(value kEngineVersion)-$system-avx2"
folder=build/release/$system
out=build/release/$name
flags=(-DCMAKE_BUILD_TYPE=Release -DAURORA_MARCH_NATIVE=OFF -DAURORA_ARCH=x86-64-v3 -DCMAKE_EXE_LINKER_FLAGS=-static)
if [ "$system" = windows ]; then
  # Without a profile: the benchmark would have to write it from Windows.
  flags+=(-DCMAKE_SYSTEM_NAME=Windows -DCMAKE_CXX_COMPILER=${MINGW_ROOT:+$MINGW_ROOT/usr/bin/}x86_64-w64-mingw32-g++-posix)
  out=$out.exe
  program=.exe
fi
configure() { cmake -S . -B "$folder" "${flags[@]}" "$@" > /dev/null; }
build() { cmake --build "$folder" -j"$jobs" --target "$@" > "$folder/build.log" || { tail -30 "$folder/build.log"; exit 1; }; }
nodes() { "$folder/bench$program" 11 | tr -d '\r' | tail -1; }

if [ "$system" = linux ]; then
  configure -DAURORA_ENABLE_LTO=OFF -DAURORA_PROFILE=generate
  find "$folder" -name '*.gcda' -delete
  build bench
  before=$(nodes)
  configure -DAURORA_ENABLE_LTO=ON -DAURORA_PROFILE=use
else
  configure -DAURORA_ENABLE_LTO=ON
fi
build bench uci
after=$(nodes)
expected=${BENCH:-${before%% *}}
if [ -n "$expected" ] && [ "${after%% *}" != "$expected" ]; then
  echo "This build searched ${after%% *} nodes, not $expected: do not release it." >&2
  exit 1
fi
cp "$folder/uci$program" "$out"
strip "$out" 2>/dev/null || true
echo "$out: $after"
