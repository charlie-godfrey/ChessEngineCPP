// Searches a fixed set of positions to a fixed depth. The total node count only
// changes when search or evaluation behaviour does, so it works as a signature:
// a pure refactor or speed-up must leave it the same.
#include "nnue.h"
#include "position.h"
#include "search.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

constexpr int kDefaultDepth = 10;

constexpr const char* kPositions[] = {
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
  "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
  "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
  "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
  "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
  "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
  "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 2 5",
  "rnbqkb1r/ppp1pppp/5n2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR b KQkq - 2 3",
  "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2PP1N2/PP3PPP/RNBQ1RK1 w - - 0 7",
  "r2q1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 b - - 0 10",
  "2rq1rk1/pb1nbppp/1p2pn2/2pp4/3P1B2/2PBPN2/PPQN1PPP/R4RK1 w - - 4 12",
  "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
  "8/7p/5k2/5p2/p1p2P2/Pr1pPK2/1P1R3P/8 b - - 0 1",
  "5rk1/1ppb3p/p1pb4/6q1/3P1p1r/2P1R2P/PP1BQ1P1/5RKN w - - 0 1",
  "r1bq2rk/pp3pbp/2p1p1pQ/7P/3P4/2PB1N2/PP3PPR/2KR4 w - - 0 1",
  "5k2/6pp/p1qN4/1p1p4/3P4/2PKP2Q/PP3r2/3R4 b - - 0 1",
  "7k/p7/1R5K/6r1/6p1/6P1/8/8 w - - 0 1",
  "rnbqkb1r/pppp1ppp/8/4P3/6n1/7P/PPPNPPP1/R1BQKBNR b KQkq - 0 1",
  "r4q1k/p2bR1rp/2p2Q1N/5p2/5p2/2P5/PP3PPP/R5K1 w - - 0 1",
  "3q1rk1/p4pp1/2pb3p/3p4/6Pr/1PNQ4/P1PB1PP1/4RRK1 b - - 0 1",
  "8/8/8/8/5kp1/P7/8/1K1N4 w - - 0 1",
  "8/8/8/5N2/8/p7/8/2NK3k w - - 0 1",
  "8/3k4/8/8/8/4B3/4KB2/2B5 w - - 0 1",
  "8/8/1P6/5pr1/8/4R3/7k/2K5 w - - 0 1",
  "8/2p4P/8/kr6/6R1/8/8/1K6 w - - 0 1",
  "8/8/3P3k/8/1p6/8/1P6/1K3n2 b - - 0 1",
  "8/R7/2q5/8/6k1/8/1P5p/K6R w - - 0 124",
  "6k1/3b3r/1p1p4/p1n2p2/1PPNpP1q/P3Q1p1/1R1RB1P1/5K2 b - - 0 1",
  "r2r1n2/pp2bk2/2p1p2p/3q4/3PN1QP/2P3R1/P4PP1/5RK1 w - - 0 1",
};

}  // namespace

int main(int argc, char** argv) {
  int depth = kDefaultDepth;
  if (argc > 1) {
    depth = std::atoi(argv[1]);
    if (depth < 1 || depth > aurora::kMaxDepth) {
      std::cerr << "Usage: bench [depth 1-" << aurora::kMaxDepth << "]\n";
      return 1;
    }
  }

  if (!aurora::nnue::loadDefault()) {
    std::cerr << "The built-in network does not load\n";
    return 1;
  }
  aurora::nnue::setEnabled(true);

  aurora::Search search;
  std::uint64_t total_nodes = 0;
  std::chrono::steady_clock::duration total_time{};
  int index = 0;

  for (const char* fen : kPositions) {
    aurora::Position position;
    if (!position.setFromFEN(fen)) {
      std::cerr << "Invalid bench position: " << fen << "\n";
      return 1;
    }
    search.clear();  // Keep each position's count independent of the others.
    const auto start = std::chrono::steady_clock::now();
    const aurora::Move best = search.start(position, depth);
    total_time += std::chrono::steady_clock::now() - start;
    total_nodes += search.nodesSearched();
    std::cout << ++index << ". " << aurora::toUci(best) << " " << search.nodesSearched()
              << " nodes  " << fen << "\n";
  }

  const auto ms = std::max<std::int64_t>(
      1, std::chrono::duration_cast<std::chrono::milliseconds>(total_time).count());
  std::cout << "\nDepth " << depth << ", " << ms << " ms\n"
            << total_nodes << " nodes " << total_nodes * 1000 / static_cast<std::uint64_t>(ms)
            << " nps\n";
  return 0;
}
