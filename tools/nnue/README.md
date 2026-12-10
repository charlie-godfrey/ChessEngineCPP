# Training the NNUE evaluation

The network has 768 inputs (piece, colour and square), one layer of 256 for each
side's view of the board, and a single output. `src/nnue_format.h` defines it once
for the engine and these tools, and `aurora_eval_tests` checks that both compute
the same score.

Everything runs on the CPU. Build in Release first:

```bash
cmake -S . -B build
cmake --build build -j
```

## 1. Prepare the data

Download and unpack `lichess_db_eval.jsonl` from <https://database.lichess.org/#evals>.

```bash
./build/nnue_sample --dataset lichess_db_eval.jsonl --out nnue_data.bin
```

This keeps the deepest evaluation of every quiet position, meaning the side to move
is not in check and its best move is not a capture or promotion. It shuffles the
result and writes 32 bytes per position. It needs the same space again for temporary
files. `--max-lines` limits the input for a quick trial.

## 2. Train

```bash
./build/nnue_train --data nnue_data.bin --out aurora.nnue --positions 2e9
```

The network is saved 40 times along the way, so a run can be stopped early. Watch
the "held out" loss, which is measured on positions the network never trains on. If
it rises while "loss" keeps falling, use more data rather than more passes.

At the end the file is loaded into the engine and compared with the trainer and with
the hand-crafted evaluation.

## 3. Test it

```text
setoption name NNUEFile value /path/to/aurora.nnue
```

A lower loss does not guarantee stronger play. Run a match against the previous
network, for example in fastchess or cutechess-cli, before adopting a new one.
