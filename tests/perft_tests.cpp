#include "movegen.h"
#include "makemove.h"
#include "perft.h"
#include "position.h"
#include "check.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

struct PerftCase {
  const char* name;
  const char* fen;
  int depth;
  std::uint64_t nodes;
};

// Node counts are the published ones, not output from this engine.
constexpr PerftCase kCases[] = {
  {"startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281},
  {"kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862},
  {"position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624},
  {"position 4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333},
  {"position 5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379},
  {"position 6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 3, 89890},
  {"illegal en passant 1", "3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", 6, 1134888},
  {"illegal en passant 2", "8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1", 6, 1015133},
  {"en passant gives check", "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 6, 1440467},
  {"short castling gives check", "5k2/8/8/8/8/8/8/4K2R w K - 0 1", 6, 661072},
  {"long castling gives check", "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", 6, 803711},
  {"castling rights lost", "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", 4, 1274206},
  {"castling prevented", "r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", 4, 1720476},
  {"promote out of check", "2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", 6, 3821001},
  {"discovered check", "8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1", 5, 1004658},
  {"promote to give check", "4k3/1P6/8/8/8/8/K7/8 w - - 0 1", 6, 217342},
  {"underpromote to give check", "8/P1k5/K7/8/8/8/8/8 w - - 0 1", 6, 92683},
  {"self stalemate", "K1k5/8/P7/8/8/8/8/8 w - - 0 1", 6, 2217},
  {"stalemate and checkmate 1", "8/k1P5/8/1K6/8/8/8/8 w - - 0 1", 7, 567584},
  {"stalemate and checkmate 2", "8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1", 4, 23527},
};

bool contains(const aurora::MoveList& moves, aurora::Move move) {
  return std::find(moves.data(), moves.data() + moves.size(), move) !=
         moves.data() + moves.size();
}

// At every node: the specialised generators must agree with the full one, and
// givesCheck must agree with actually playing the move.
void check_consistency(aurora::Position& position, int depth) {
  using namespace aurora;
  MoveList legal;
  generateLegalMoves(position, legal);

  MoveList tactical;
  generateLegalTacticalMoves(position, tactical);
  MoveList pseudo;
  generateMoves(position, pseudo);
  MoveList staged;
  generateCaptures(position, staged);
  generateQuiets(position, staged);
  CHECK(staged.size() == pseudo.size());

  std::size_t expected_tactical = 0;
  CheckSquares checks;
  for (std::size_t i = 0; i < legal.size(); ++i) {
    const Move move = legal[i];
    const PieceType promotion = promotion_piece(move);
    const bool is_tactical = promotion == PieceType::Queen ||
        (captured_piece(move) != Piece::None && promotion == PieceType::None);
    CHECK(contains(tactical, move) == is_tactical);
    expected_tactical += is_tactical;
    CHECK(contains(pseudo, move));
    CHECK(contains(staged, move));

    const bool predicted = givesCheck(position, move);
    CHECK(checks.givenBy(position, move) == predicted);
    const std::string before = position.toFEN();
    const ZobristKey key = position.key();
    Undo undo;
    doMove(position, move, undo);
    CHECK(position.verify());
    CHECK(predicted == position.inCheck(position.side_to_move()));
    if (depth > 1) {
      check_consistency(position, depth - 1);
    }
    undoMove(position, move, undo);
    CHECK(position.verify());
    CHECK(position.key() == key);
    CHECK(position.toFEN() == before);
  }
  CHECK(tactical.size() == expected_tactical);
}

}  // namespace

int main() {
  for (const PerftCase& test : kCases) {
    aurora::Position position;
    CHECK(position.setFromFEN(test.fen));
    const std::uint64_t nodes = aurora::perft(position, test.depth);
    if (nodes != test.nodes) {
      std::cerr << "[FAIL] " << test.name << " depth " << test.depth << ": expected "
                << test.nodes << ", got " << nodes << "\n";
      return 1;
    }
    std::cout << "[OK] " << test.name << "\n";
  }

  for (const PerftCase& test : kCases) {
    aurora::Position position;
    CHECK(position.setFromFEN(test.fen));
    check_consistency(position, 2);
  }
  std::cout << "[OK] Generators, givesCheck and make/unmake agree\n";
  return 0;
}
