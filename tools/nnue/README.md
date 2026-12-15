# Training the NNUE evaluation

Each side's view of the board has 768 inputs (piece, colour and square) for each of
3 king zones, mirrored so that its king is on files a-d, feeding one layer of 1024.
One of 32 output heads, chosen from the number of pieces, the queens and the pawn
layout much as Stockfish does, gives the score. `src/nnue_format.h` defines it once
for the engine and these tools, and `aurora_eval_tests` checks that both compute the
same score.

The width is set when building, with `-DAURORA_NNUE_ACC_DIM=` (a multiple of 256),
and the engine and trainer must be built with the same width. The built-in network
is 1024 wide, trained on 1.9 billion positions. Its held-out loss is 0.00784,
against 0.00839 for the same design at 512 wide. It evaluates more slowly, so it
only drew with the 512-wide network until the search was retuned for it; after
that it scored +739 =566 -695 (+7 Elo, -5 to 20) at 2s+0.02s.

Training uses all CPU threads. At 1024 wide it takes about 4 hours per 2 billion
positions on a 4-core laptop. `-DAURORA_MARCH_NATIVE=ON` makes both the trainer's
engine checks and the engine itself faster on the machine that builds them.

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
