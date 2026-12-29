# Text for the 1.0 release

## GitHub release notes

**Singularity 1.0** is the first public release of a UCI chess engine written in C++20.

- Search: principal variation search with the usual pruning, reductions and extensions; one or more threads.
- Evaluation: a neural network built into the program, with 1024 units per side, 12 king zones, and inputs for which pieces attack which.
- Strength: about 3690 on the CCRL Blitz scale by our own matches against Stockfish 15 and Berserk 13, one thread, give or take 13. No official rating yet.
- Options: Hash (1 to 4096 MB), Threads (1 to 256), Move Overhead, Ponder, Contempt, Optimism, UseNNUE, NNUEFile.
- Not supported: endgame tablebases, Chess960, MultiPV. There is no opening book.

Downloads need a 64-bit processor with AVX2: `windows-avx2.exe` for Windows, `linux-avx2` for Linux.

The network was trained with bullet on Stockfish's public training data, not on this engine's own games.
Licence: GPL-3.0. `THIRD_PARTY.md` has the notice for bullet (MIT).

## Forum announcement (TalkChess)

Subject: Singularity 1.0 released

Hello everyone,

I have released the first public version of my chess engine, Singularity 1.0. It is a UCI engine in C++20 with a
neural network evaluation, and is open source under the GPL-3.0.

- Download and source: https://github.com/charlie-godfrey/ChessEngineCPP/releases
- Programs for Windows and Linux; both need a processor with AVX2
- Strength: roughly 3690 on the CCRL Blitz scale, from 400 games of my own against Stockfish 15 and Berserk 13
- Supports several threads and up to 4 GB of hash. No opening book, and no tablebase or Chess960 support yet
- The network was trained with bullet on Stockfish's public training data
- It was developed under the name Aurora, but is not related to Aurora or NARC Singularity on the CCRL lists

I would be glad if anyone wanted to test it, and to hear about any problems.

Charlie Godfrey
