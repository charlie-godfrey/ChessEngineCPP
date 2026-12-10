#pragma once

#include "move.h"
#include "position.h"

namespace aurora {

// State that doMove cannot work out again when the move is taken back.
struct Undo {
  Piece captured = Piece::None;
  Square captured_square = Square::None;
  std::uint8_t castling_rights = 0;
  Square ep_square = Square::None;
  bool nnue_pushed = false;
  int halfmove_clock = 0;
  int plies_since_null = 0;
  ZobristKey key = 0;
};

void doMove(Position& position, Move move, Undo& undo);
void undoMove(Position& position, Move move, const Undo& undo);

// Pass the turn without moving. Only valid when the side to move is not in check.
void doNullMove(Position& position, Undo& undo);
void undoNullMove(Position& position, const Undo& undo);

}  // namespace aurora
