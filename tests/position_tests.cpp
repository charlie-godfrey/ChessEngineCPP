#include "makemove.h"
#include "movegen.h"
#include "position.h"
#include "check.h"


namespace {

constexpr const char* kStart = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

void test_invalid_fens_leave_position_untouched() {
  const char* invalid[] = {
    "",
    "not a fen",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",   // side to move
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQxq - 0 1",   // castling
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e9 0 1",  // en passant
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - x 1",   // halfmove clock
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 99999999999 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1",            // missing rank
    "rnbqkbnr/ppppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  // nine files
    "8/8/8/8/8/8/8/8 w - - 0 1",                                  // no kings
    "4k3/8/8/8/8/8/8/8 w - - 0 1",                                // one king
    "4k3/8/8/8/8/8/8/K3K3 w - - 0 1",                             // two white kings
    "4k2P/8/8/8/8/8/8/4K3 w - - 0 1",                             // pawn on rank 8
    "4k3/8/8/8/8/8/8/p3K3 w - - 0 1",                             // pawn on rank 1
    "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1",                            // can capture the king
    "QQQQk3/QQQQQQQQ/QQQQQQ2/8/8/8/8/4K3 b - - 0 1",              // too many pieces
  };
  for (const char* fen : invalid) {
    aurora::Position position;
    CHECK(!position.setFromFEN(fen));
    CHECK(position.toFEN() == kStart);
    CHECK(position.verify());
  }
}

void test_unsupported_rights_are_dropped() {
  aurora::Position position;
  // No rook on h1, and black's king is not on e8.
  CHECK(position.setFromFEN("r4k1r/8/8/8/8/8/8/R3K3 w KQkq - 0 1"));
  CHECK(position.toFEN() == "r4k1r/8/8/8/8/8/8/R3K3 w Q - 0 1");
  // No pawn on e5 that could have just moved past e6.
  CHECK(position.setFromFEN("4k3/8/8/3P4/8/8/8/4K3 w - e6 0 1"));
  CHECK(position.ep_square() == aurora::Square::None);
  // Wrong rank for the side to move.
  CHECK(position.setFromFEN("4k3/8/8/8/4P3/8/8/4K3 w - e3 0 1"));
  CHECK(position.ep_square() == aurora::Square::None);
  CHECK(position.verify());
}

void test_fullmove_number_counts_full_moves() {
  aurora::Position position;
  const char* line[] = {"g1f3", "g8f6", "f3g1"};
  const int expected[] = {1, 2, 2};
  for (int i = 0; i < 3; ++i) {
    aurora::MoveList moves;
    aurora::generateLegalMoves(position, moves);
    for (std::size_t m = 0; m < moves.size(); ++m) {
      if (aurora::toUci(moves[m]) == line[i]) {
        position.apply_move(moves[m]);
        break;
      }
    }
    CHECK(position.fullmove_number() == expected[i]);
  }
}

void test_en_passant_square_only_when_it_can_be_taken() {
  aurora::Position position;
  const auto play = [&](const char* text) {
    aurora::MoveList moves;
    aurora::generateLegalMoves(position, moves);
    for (std::size_t m = 0; m < moves.size(); ++m) {
      if (aurora::toUci(moves[m]) != text) continue;
      position.apply_move(moves[m]);
      CHECK(position.verify());
      return;
    }
    CHECK(false);
  };
  // Nothing can take on e3, so the position is the same when it comes back.
  position.set_startpos();
  play("e2e4");
  CHECK(position.ep_square() == aurora::Square::None);
  const aurora::ZobristKey key = position.key();
  for (const char* move : {"g8f6", "g1f3", "f6g8", "f3g1"}) play(move);
  CHECK(position.key() == key);
  aurora::Position from_fen;
  CHECK(from_fen.setFromFEN("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"));
  CHECK(from_fen.key() == key);

  // A pawn on d4 can.
  CHECK(position.setFromFEN("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1"));
  play("e2e4");
  CHECK(position.ep_square() == aurora::Square::E3);
  CHECK(from_fen.setFromFEN(position.toFEN()));
  CHECK(from_fen.key() == position.key());
  // Not across the edge of the board.
  CHECK(position.setFromFEN("4k3/8/8/8/7p/8/P7/4K3 w - - 0 1"));
  play("a2a4");
  CHECK(position.ep_square() == aurora::Square::None);
  // Nor if it is pinned: with both pawns gone the rook would attack the king.
  CHECK(position.setFromFEN("8/8/8/8/k2p3R/8/4P3/4K3 w - - 0 1"));
  play("e2e4");
  CHECK(position.ep_square() == aurora::Square::None);
}

void test_null_move_round_trip() {
  aurora::Position position;
  CHECK(position.setFromFEN("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"));
  const std::string fen = position.toFEN();
  const aurora::ZobristKey key = position.key();
  aurora::Undo undo;
  aurora::doNullMove(position, undo);
  CHECK(position.side_to_move() == aurora::Color::Black);
  CHECK(position.ep_square() == aurora::Square::None);
  CHECK(position.verify());
  aurora::undoNullMove(position, undo);
  CHECK(position.toFEN() == fen);
  CHECK(position.key() == key);
}

void test_insufficient_material() {
  const auto insufficient = [](const char* fen) {
    aurora::Position position;
    CHECK(position.setFromFEN(fen));
    return position.hasInsufficientMaterial();
  };
  CHECK(insufficient("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
  CHECK(insufficient("4k3/8/8/8/8/8/8/4KN2 w - - 0 1"));
  CHECK(insufficient("4kb2/8/8/8/8/8/8/4K3 w - - 0 1"));
  CHECK(insufficient("4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1"));     // same-coloured bishops
  CHECK(!insufficient("2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1"));   // opposite-coloured
  CHECK(!insufficient("4kn2/8/8/8/8/8/8/4KN2 w - - 0 1"));
  CHECK(!insufficient("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"));
  CHECK(!insufficient("4k3/8/8/8/8/8/8/R3K3 w - - 0 1"));
}

}  // namespace

int main() {
  test_invalid_fens_leave_position_untouched();
  test_unsupported_rights_are_dropped();
  test_fullmove_number_counts_full_moves();
  test_en_passant_square_only_when_it_can_be_taken();
  test_null_move_round_trip();
  test_insufficient_material();

  {
    aurora::Position position;
    const char* start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    CHECK(position.setFromFEN(start));
    CHECK(position.verify());
    CHECK(position.toFEN() == start);
    CHECK(position.piece_on(aurora::Square::E1) == aurora::Piece::WhiteKing);
    CHECK(position.piece_on(aurora::Square::E8) == aurora::Piece::BlackKing);
  }

  {
    aurora::Position position;
    const char* fen = "r1bqkbnr/pppppppp/2n5/8/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2";
    CHECK(position.setFromFEN(fen));
    CHECK(position.verify());
    CHECK(position.toFEN() == fen);
  }

  {
    aurora::Position position;
    const char* fen = "rnbqkbnr/pp1ppppp/8/8/2pP4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 2";
    CHECK(position.setFromFEN(fen));
    CHECK(position.verify());
    CHECK(position.toFEN() == fen);
    // Black's pawn on c5 cannot take on d3, so the square is left out.
    CHECK(position.setFromFEN("rnbqkbnr/pp1ppppp/8/2p5/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 2"));
    CHECK(position.verify());
    CHECK(position.toFEN() == "rnbqkbnr/pp1ppppp/8/2p5/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 2");
  }

  return 0;
}
