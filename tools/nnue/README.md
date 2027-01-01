# Training the NNUE evaluation

Each side's view of the board has 768 inputs (piece, colour and square) for each of
12 king zones, mirrored so that its king is on files a-d, feeding one layer of 1024.
Another 59,808 inputs, one for each piece that attacks another, feed 512 of those units
(`src/threats.h`). The trainer here does not know them: they count as zero in its networks.
One of 32 output heads, chosen from the number of pieces, the queens and the pawn
layout much as Stockfish does, gives the score. `src/nnue_format.h` defines it once
for the engine and these tools, and `aurora_eval_tests` checks that both compute the
same score.

The width is set when building, with `-DAURORA_NNUE_ACC_DIM=` (a multiple of 256),
the king zones with `-DAURORA_NNUE_KING_ZONES=` (8, 12 or 32) and the units the threats reach with
`-DAURORA_NNUE_THREAT_DIM=` (0 for none); the engine and trainer must be built with the same
values. A build folder keeps the values it was first configured with. The built-in network was
trained with bullet on a GPU, on Stockfish data, not with the trainer here. It started from the
1024 most useful units of the 1536-wide network before it, without threats, and scored +32 Elo
(18 to 46) against that one over 556 games at 8s+0.08s.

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
