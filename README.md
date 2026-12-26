# Aurora Chess Engine (C++20)

A UCI chess engine in C++20: magic-bitboard move generation, a principal variation
search with the usual pruning and extensions, and an NNUE evaluation whose network
(`networks/aurora.nnue`) is built in. A hand-crafted evaluation is also available.
The tools to tune and [train](tools/nnue/README.md) both are included.

## Build (Linux: clang/gcc)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Optional toggles:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAURORA_ENABLE_LTO=ON \
  -DAURORA_MARCH_NATIVE=ON
cmake --build build -j
```

Run:

```bash
./build/aurora_cli
./build/perft
./build/bench
./build/uci
```

## Use with a UCI-compatible GUI (Linux/macOS)

Set the GUI's engine command to the absolute path of `run_uci.sh` (for example,
`/path/to/ChessEngineCPP/run_uci.sh`) and select the UCI protocol. The script
builds the `uci` target if it is missing, then replaces itself with the engine
process so the GUI communicates with the engine over standard input/output.
Build output is sent to standard error, not the UCI protocol stream.

On Windows, select `build\Release\uci.exe` as the engine executable after
building with CMake.

## Build (Windows: MSVC)

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Optional toggles (set once during configure):

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DAURORA_ENABLE_LTO=ON
cmake --build build --config Release
```

Run (PowerShell):

```powershell
.\build\Release\aurora_cli.exe
.\build\Release\perft.exe
.\build\Release\bench.exe
.\build\Release\uci.exe
```

## UCI support

`go` understands `depth`, `nodes`, `mate`, `movetime`, `infinite`, `ponder`,
`searchmoves` and the clock parameters, and `ponderhit` is supported. Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `Hash` | 64 | Hash table size in MB |
| `Threads` | 1 | Search threads; more than one makes results vary from run to run |
| `Move Overhead` | 10 | Milliseconds kept back each move, with a clock or a fixed time per move, for the GUI; raise it if the engine loses on time |
| `Ponder` | false | Tells the GUI the engine can think on the opponent's time |
| `Contempt` | 0 | Centipawns by which a draw counts as worse than level for Aurora, which then also avoids exchanges; for weaker opponents, about 20 to 50. Below 0 it welcomes a draw. Not used in infinite analysis |
| `Optimism` | 4 | Centipawns, at most, added for the side that is already ahead, more so with more pieces left |
| `UseNNUE` | true | Use the neural network rather than the hand-crafted evaluation |
| `NNUEFile` | `<empty>` | Use this network instead of the built-in one |

## Tests

```bash
ctest --test-dir build --output-on-failure
```

The checks run in every build type. For assertions and memory checks as well:

```bash
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-O1 -fsanitize=address,undefined"
cmake --build build-debug -j
ctest --test-dir build-debug --output-on-failure
```

## Bench

`./build/bench [depth]` searches 30 fixed positions and prints the total node
count and speed. The count is deterministic, so quote it in commit messages: a
refactor or speed-up must leave it unchanged, and a change to search or evaluation
should be confirmed with self-play (for example an SPRT in fastchess or
cutechess-cli) rather than with tests alone.
