#include "movegen.h"
#include "position.h"
#include "check.h"
#include "makemove.h"

#include <algorithm>
#include <random>
#include <vector>

namespace {

using namespace aurora;

std::vector<Move> sorted(const MoveList& moves) {
  std::vector<Move> out(moves.data(), moves.data() + moves.size());
  std::sort(out.begin(), out.end());
  return out;
}

// Plays random games and checks at every position that the split generators add up
// to generateLegalMoves, and that isLegalMove agrees with it: on moves from other
// positions, on moves with one bit changed, and on random numbers.
void testAgainstFullGenerator() {
  const char* const starts[] = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
      "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
      "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
      "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
  };
  std::mt19937 random(7);
  std::vector<Move> pool;  // Every move seen in recent positions.
  long legal_seen = 0, en_passant = 0, castles = 0, promotions = 0, in_check = 0;
  for (int game = 0; game < 300; ++game) {
    Position position;
    CHECK(position.setFromFEN(starts[game % 6]));
    for (int ply = 0; ply < 80; ++ply) {
      MoveList all, noisy, rest;
      generateLegalMoves(position, all);
      generateLegalNoisyMoves(position, noisy);
      generateLegalQuietMoves(position, rest);
      for (std::size_t i = 0; i < noisy.size(); ++i) {
        CHECK(captured_piece(noisy[i]) != Piece::None ||
              promotion_piece(noisy[i]) == PieceType::Queen);
      }
      MoveList both = noisy;
      for (std::size_t i = 0; i < rest.size(); ++i) {
        CHECK(captured_piece(rest[i]) == Piece::None &&
              promotion_piece(rest[i]) != PieceType::Queen);
        both.push(rest[i]);
      }
      const std::vector<Move> legal = sorted(all);
      CHECK(sorted(both) == legal);

      const auto check = [&](Move move) {
        CHECK(isLegalMove(position, move) ==
              std::binary_search(legal.begin(), legal.end(), move));
      };
      in_check += position.inCheck(position.side_to_move());
      for (const Move move : legal) {
        check(move);
        for (int bit = 0; bit < 32; ++bit) check(move ^ (1u << bit));
        ++legal_seen;
        en_passant += any_flag(move_flags(move), MoveFlags::EnPassant);
        castles += any_flag(move_flags(move), MoveFlags::Castle);
        promotions += promotion_piece(move) != PieceType::None;
        if (pool.size() < 4096) pool.push_back(move);
        else pool[random() % pool.size()] = move;
      }
      for (const Move move : pool) check(move);
      for (int i = 0; i < 100; ++i) check(static_cast<Move>(random()));

      if (legal.empty()) break;
      Undo undo;
      doMove(position, legal[random() % legal.size()], undo);
    }
  }
  // The games must have reached the special cases.
  CHECK(legal_seen > 100000 && en_passant > 50 && castles > 500 && promotions > 1000 &&
        in_check > 500);
}

}  // namespace

int main() {
  {
    aurora::Position position;
    aurora::MoveList moves;
    aurora::generateLegalMoves(position, moves);
    CHECK(moves.size() == 20);
  }

  {
    aurora::Position position;
    const char* fen = "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1";
    CHECK(position.setFromFEN(fen));
    CHECK(position.inCheck(aurora::Color::Black));
    aurora::MoveList moves;
    aurora::generateLegalMoves(position, moves);
    CHECK(moves.size() == 4);
  }

  {
    aurora::Position position;
    const char* fen = "k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1";
    CHECK(position.setFromFEN(fen));
    CHECK(!position.inCheck(aurora::Color::White));
    aurora::MoveList moves;
    aurora::generateLegalMoves(position, moves);
    CHECK(moves.size() == 10);
  }

  testAgainstFullGenerator();
  return 0;
}
