#pragma once

#include "move.h"
#include "position.h"

namespace aurora {

// Pseudo-legal generators: the moves may leave the mover's own king in check.
void generateCaptures(const Position& position, MoveList& moves);
void generateQuiets(const Position& position, MoveList& moves);
void generateMoves(const Position& position, MoveList& moves);

// All strictly legal moves.
void generateLegalMoves(const Position& position, MoveList& moves);

// Legal captures (including en passant) plus promotions to a queen, for use in
// quiescence search. Underpromotions are left out.
void generateLegalTacticalMoves(const Position& position, MoveList& moves);

// The legal moves in two parts, for a search that may not need the second: every
// capture and queen promotion, and everything else.
void generateLegalNoisyMoves(const Position& position, MoveList& moves);
void generateLegalQuietMoves(const Position& position, MoveList& moves);

// Whether generateLegalMoves would produce exactly this move. Any value is allowed.
bool isLegalMove(const Position& position, Move move);

// Whether a legal move checks the opponent, worked out without playing it.
bool givesCheck(const Position& position, Move move);

// givesCheck() for many moves of one position: finds the squares from which each kind of
// piece would check, and the pieces that stand in the way of a check, only once, when
// first needed.
class CheckSquares {
 public:
  // Only whether the piece itself would check, for a move that is not a promotion.
  bool direct(const Position& position, Move move) {
    if (king_ < 0) find(position);
    return squares_[static_cast<int>(piece_type_of(moved_piece(move)))] >>
               square_index(to_square(move)) & 1;
  }
  bool givenBy(const Position& position, Move move) {
    if (promotion_piece(move) != PieceType::None ||
        any_flag(move_flags(move), MoveFlags::EnPassant) ||
        any_flag(move_flags(move), MoveFlags::Castle)) {
      return givesCheck(position, move);
    }
    if (king_ < 0) find(position);
    const int from = square_index(from_square(move));
    const int to = square_index(to_square(move));
    if (squares_[static_cast<int>(piece_type_of(moved_piece(move)))] >> to & 1) return true;
    // A piece in the way uncovers a check unless it stays on the line.
    return (blockers_ >> from & 1) && !(LineBB[king_][from] >> to & 1);
  }

 private:
  void find(const Position& position);
  int king_ = -1;  // The enemy king's square, or -1 before the first use.
  Bitboard squares_[6];
  Bitboard blockers_;
};

}  // namespace aurora
