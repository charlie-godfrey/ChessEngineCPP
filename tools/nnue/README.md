# Training the NNUE evaluation

The network has 768 inputs (piece, colour and square), one layer of 512 for each
side's view of the board, and a single output. `src/nnue_format.h` defines it once
for the engine and these tools, and `aurora_eval_tests` checks that both compute
the same score.

The width is set when building, with `-DAURORA_NNUE_ACC_DIM=` (a multiple of 256),
and the engine and trainer must be built with the same width. The built-in network
is 512 wide. Against the earlier 256-wide network, trained on the same data for the
same 2 billion positions, it scored +412 =285 -303 (+38 Elo, 19 to 56) at 2s+0.02s,
despite evaluating at about half the speed.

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

The run is checked 40 times along the way. Each time the "held out" loss, measured on
positions the network never trains on, is the lowest so far, the network is saved. A
run can therefore be stopped early, and a bad stretch cannot spoil the result. If
that loss rises while the training loss keeps falling, use more data rather than more passes.

At the end the file is loaded into the engine and compared with the trainer and with
the hand-crafted evaluation.

## 3. Test it

```text
setoption name NNUEFile value /path/to/aurora.nnue
```

A lower loss does not guarantee stronger play. Run a match against the previous
network, for example in fastchess or cutechess-cli, before adopting a new one. To make
it the default, replace `networks/aurora.nnue` and rebuild.
