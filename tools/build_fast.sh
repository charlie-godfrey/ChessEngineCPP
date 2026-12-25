#!/bin/bash
# The fastest build of the engine for this computer: link-time optimisation, guided by a
# profile of the benchmark. It plays exactly the same moves as a normal build for the same
# nodes, roughly 7-12% faster.
#   tools/build_fast.sh [folder] [targets...]     default: build/fast, uci and bench
# JOBS=n limits how many compilers run at once.
set -e
cd "$(dirname "$0")/.."
folder=${1:-build/fast}
shift || true
targets=${*:-uci bench}
jobs=${JOBS:-$(nproc)}
configure() {
  cmake -S . -B "$folder" -DCMAKE_BUILD_TYPE=Release -DAURORA_MARCH_NATIVE=ON "$@" > /dev/null
}
nodes() { "$folder/bench" 11 | tail -1; }

configure -DAURORA_ENABLE_LTO=OFF -DAURORA_PROFILE=generate
find "$folder" -name '*.gcda' -delete  # From an earlier run, perhaps of other code.
cmake --build "$folder" -j"$jobs" --target bench > /dev/null
echo "profiling"
before=$(nodes)
configure -DAURORA_ENABLE_LTO=ON -DAURORA_PROFILE=use
cmake --build "$folder" -j"$jobs" --target bench $targets > /dev/null
after=$(nodes)
if [ "${before%% *}" != "${after%% *}" ]; then
  echo "The fast build searched ${after%% *} nodes, not ${before%% *}: do not use it." >&2
  exit 1
fi
echo "$folder: $after"
