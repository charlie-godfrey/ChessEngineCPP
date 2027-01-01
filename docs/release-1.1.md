# Text for the 1.1 release

## GitHub release notes

**Singularity 1.1** is a faster version of 1.0 with a few search improvements. The network is the same.

- Speed: searches about 9% more positions per second than 1.0 on my laptop, mostly from a faster first network layer and threat updates.
- Search: pinned pieces are handled when working out exchanges, the search window is narrowed after a fail low, and lines longer than a mate already found are skipped.
- Strength: roughly 3710 on the CCRL Blitz scale, by my own match against Berserk 13 on one thread: 33 wins, 50 losses and 576 draws. 13 of the wins were on time, and the estimate leaves those out. No official rating yet.
- Options: unchanged from 1.0.
- Not supported: endgame tablebases, Chess960, MultiPV. There is no opening book.

Downloads need a 64-bit processor with AVX2: `windows-avx2.exe` for Windows, `linux-avx2` for Linux.

The network was trained with bullet on Stockfish's public training data, not on this engine's own games.
Licence: GPL-3.0. `THIRD_PARTY.md` has the notice for bullet (MIT).

## Forum announcement (TalkChess, Computer Chess Club: General Topics)

Subject: Singularity 1.1 released

```
Hello everyone,

I'd like to share my chess engine, [b]Singularity 1.1[/b]. It is a UCI engine written in C++20 with an NNUE evaluation, and it is open source under the GPL-3.0.

I first wrote it in C# at secondary school, rewrote it in C++ during college, and have come back to it at university. Most of the recent progress came from moving to a neural network and refining the search.

[b]Download and source:[/b] [url]https://github.com/charlie-godfrey/Singularity/releases/tag/v1.1[/url]

[list]
[*]Programs for 64-bit Windows and Linux; both need a processor with AVX2
[*]Strength: roughly 3710 on the CCRL Blitz scale by my own testing on one thread. Against Berserk 13 it scored +33 -50 =576; 13 of those wins were on time, and I left them out of the estimate. It has no official rating yet
[*]Network: 1024 units per side, 12 king zones, and inputs for which pieces attack which
[*]Several threads and up to 4 GB of hash
[*]No opening book, and no tablebase, Chess960 or MultiPV support yet
[/list]
The network was trained with [url=https://github.com/jw1912/bullet]bullet[/url] on Stockfish's public training data, not on the engine's own games. I have used Claude, an AI assistant, for much of the recent development, as the commit history shows.

The engine was developed under the name Aurora, but it is not related to the Aurora or NARC Singularity on the rating lists.

I'd be very glad if anyone wanted to test it, and I'd like to hear about any problems you find.

Charlie Godfrey
```

## Short reply for the "New engine releases" thread

```
[b]Singularity 1.1[/b] - UCI, C++20, NNUE, GPL-3.0, Windows and Linux (AVX2)
[url]https://github.com/charlie-godfrey/Singularity/releases/tag/v1.1[/url]
```
