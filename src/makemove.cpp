#include "makemove.h"

#include "bitboard.h"
#include "nnue.h"
#include "zobrist.h"

#include <array>
#include <cassert>

namespace aurora {

namespace {

// Castling rights that survive a move touching each square. Covers king moves,
// rook moves and rook captures alike.
constexpr std::array<std::uint8_t, 64> make_castling_masks() {
  std::array<std::uint8_t, 64> masks{};
  for (auto& mask : masks) {
    mask = 15;
  }
  masks[square_index(Square::E1)] = 15 & ~3;
  masks[square_index(Square::H1)] = 15 & ~1;
  masks[square_index(Square::A1)] = 15 & ~2;
  masks[square_index(Square::E8)] = 15 & ~12;
  masks[square_index(Square::H8)] = 15 & ~4;
  masks[square_index(Square::A8)] = 15 & ~8;
  return masks;
}

constexpr std::array<std::uint8_t, 64> kCastlingMasks = make_castling_masks();

struct RookMove {
  Square from;
  Square to;
};

constexpr RookMove castling_rook(Square king_to) {
  switch (king_to) {
    case Square::G1: return {Square::H1, Square::F1};
    case Square::C1: return {Square::A1, Square::D1};
    case Square::G8: return {Square::H8, Square::F8};
    default: return {Square::A8, Square::D8};
  }
}

inline ZobristKey piece_key(Piece piece, Square square) {
  return zobrist::piece[static_cast<int>(color_of(piece))]
                       [static_cast<int>(piece_type_of(piece))][square_index(square)];
}

}  // namespace

void doMove(Position& position, Move move, Undo& undo) {
  const Square from = from_square(move);
  const Square to = to_square(move);
  const MoveFlags flags = move_flags(move);
  const Color us = position.side_to_move_;
  const Color them = opposite(us);
  const Piece moving = position.piece_on(from);
  const bool is_pawn = piece_type_of(moving) == PieceType::Pawn;
  const PieceType promotion = promotion_piece(move);
  const Piece placed = promotion != PieceType::None ? make_piece(us, promotion) : moving;

  if (any_flag(flags, MoveFlags::EnPassant)) {
    undo.captured = make_piece(them, PieceType::Pawn);
    undo.captured_square =
        static_cast<Square>(square_index(to) + (us == Color::White ? -8 : 8));
  } else {
    undo.captured = position.piece_on(to);
    undo.captured_square = undo.captured == Piece::None ? Square::None : to;
  }
  undo.castling_rights = position.castling_rights_;
  undo.ep_square = position.ep_square_;
  undo.halfmove_clock = position.halfmove_clock_;
  undo.plies_since_null = position.plies_since_null_;
  undo.key = position.key_;

  nnue::Delta delta;
  ZobristKey key = position.key_ ^ zobrist::side;

  if (position.ep_square_ != Square::None) {
    key ^= zobrist::ep_file[file_index(file_of(position.ep_square_))];
    position.ep_square_ = Square::None;
  }

  if (undo.captured != Piece::None) {
    position.remove_piece(undo.captured_square);
    key ^= piece_key(undo.captured, undo.captured_square);
    delta.remove(undo.captured, undo.captured_square);
  }

  position.remove_piece(from);
  position.put_piece(to, placed);
  key ^= piece_key(moving, from) ^ piece_key(placed, to);
  delta.remove(moving, from);
  delta.add(placed, to);

  if (any_flag(flags, MoveFlags::Castle)) {
    const RookMove rook_move = castling_rook(to);
    const Piece rook = make_piece(us, PieceType::Rook);
    position.remove_piece(rook_move.from);
    position.put_piece(rook_move.to, rook);
    key ^= piece_key(rook, rook_move.from) ^ piece_key(rook, rook_move.to);
    delta.remove(rook, rook_move.from);
    delta.add(rook, rook_move.to);
  }

  if (any_flag(flags, MoveFlags::DoublePush)) {
    position.ep_square_ =
        static_cast<Square>(square_index(to) + (us == Color::White ? -8 : 8));
    key ^= zobrist::ep_file[file_index(file_of(position.ep_square_))];
  }

  key ^= zobrist::castling[position.castling_rights_];
  position.castling_rights_ &=
      kCastlingMasks[square_index(from)] & kCastlingMasks[square_index(to)];
  key ^= zobrist::castling[position.castling_rights_];

  position.halfmove_clock_ =
      (is_pawn || undo.captured != Piece::None) ? 0 : position.halfmove_clock_ + 1;
  ++position.plies_since_null_;
  if (us == Color::Black) {
    ++position.fullmove_number_;
  }
  position.side_to_move_ = them;
  position.key_ = key;

  undo.nnue_pushed = nnue::enabled();
  if (undo.nnue_pushed) {
    nnue::push(position, position.nnue_state_, delta);
  }

  assert(position.verify() && "Inconsistent position after doMove");
}

void undoMove(Position& position, Move move, const Undo& undo) {
  const Square from = from_square(move);
  const Square to = to_square(move);
  const Color us = opposite(position.side_to_move_);
  const Piece moving = promotion_piece(move) != PieceType::None
                           ? make_piece(us, PieceType::Pawn)
                           : position.piece_on(to);

  position.remove_piece(to);
  position.put_piece(from, moving);
  if (undo.captured != Piece::None) {
    position.put_piece(undo.captured_square, undo.captured);
  }
  if (any_flag(move_flags(move), MoveFlags::Castle)) {
    const RookMove rook_move = castling_rook(to);
    position.remove_piece(rook_move.to);
    position.put_piece(rook_move.from, make_piece(us, PieceType::Rook));
  }

  position.side_to_move_ = us;
  if (us == Color::Black) {
    --position.fullmove_number_;
  }
  position.castling_rights_ = undo.castling_rights;
  position.ep_square_ = undo.ep_square;
  position.halfmove_clock_ = undo.halfmove_clock;
  position.plies_since_null_ = undo.plies_since_null;
  position.key_ = undo.key;

  if (undo.nnue_pushed) {
    nnue::pop(position.nnue_state_);
  }

  assert(position.verify() && "Inconsistent position after undoMove");
}

void doNullMove(Position& position, Undo& undo) {
  undo.ep_square = position.ep_square_;
  undo.plies_since_null = position.plies_since_null_;
  undo.key = position.key_;

  position.key_ ^= zobrist::side;
  if (position.ep_square_ != Square::None) {
    position.key_ ^= zobrist::ep_file[file_index(file_of(position.ep_square_))];
    position.ep_square_ = Square::None;
  }
  position.plies_since_null_ = 0;
  position.side_to_move_ = opposite(position.side_to_move_);
}

void undoNullMove(Position& position, const Undo& undo) {
  position.side_to_move_ = opposite(position.side_to_move_);
  position.ep_square_ = undo.ep_square;
  position.plies_since_null_ = undo.plies_since_null;
  position.key_ = undo.key;
}

}  // namespace aurora
