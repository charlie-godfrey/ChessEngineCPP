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
  return zobrist::by_piece[static_cast<int>(piece)][square_index(square)];
}

}  // namespace

void doMove(Position& position, Move move, Undo& undo) {
  const Square from = from_square(move);
  const Square to = to_square(move);
  const MoveFlags flags = move_flags(move);
  const Color us = position.side_to_move_;
  const Piece moving = position.piece_on(from);
  const PieceType promotion = promotion_piece(move);
  const Piece placed = promotion != PieceType::None ? make_piece(us, promotion) : moving;
  const bool en_passant = any_flag(flags, MoveFlags::EnPassant);

  // Where a captured piece would stand: the target square, except en passant.
  const Square captured_square =
      en_passant ? static_cast<Square>(square_index(to) + (us == Color::White ? -8 : 8)) : to;
  const Piece captured = position.piece_on(captured_square);
  undo.captured = captured;
  undo.captured_square = captured_square;
  undo.castling_rights = position.castling_rights_;
  undo.ep_square = position.ep_square_;
  undo.halfmove_clock = position.halfmove_clock_;
  undo.plies_since_null = position.plies_since_null_;
  undo.key = position.key_;

  ZobristKey key = position.key_ ^ zobrist::side;
  if (position.ep_square_ != Square::None) {
    key ^= zobrist::ep_file[square_index(position.ep_square_) & 7];
    position.ep_square_ = Square::None;
  }

  if (captured != Piece::None) {
    position.remove_piece(captured_square);
    key ^= piece_key(captured, captured_square);
  }
  if (placed == moving) {
    position.move_piece(from, to, moving);
  } else {
    position.remove_piece(from);
    position.put_piece(to, placed);
  }
  key ^= piece_key(moving, from) ^ piece_key(placed, to);

  const bool castle = any_flag(flags, MoveFlags::Castle);
  if (castle) {
    const RookMove rook_move = castling_rook(to);
    const Piece rook = make_piece(us, PieceType::Rook);
    position.move_piece(rook_move.from, rook_move.to, rook);
    key ^= piece_key(rook, rook_move.from) ^ piece_key(rook, rook_move.to);
  }

  if (any_flag(flags, MoveFlags::DoublePush)) {
    // Only if it can be taken: otherwise the position is the same as without the square,
    // and has to have the same key for a repetition to be seen.
    const auto passed = static_cast<Square>(square_index(to) + (us == Color::White ? -8 : 8));
    if (position.canTakeEnPassant(opposite(us), passed)) {
      position.ep_square_ = passed;
      key ^= zobrist::ep_file[square_index(to) & 7];
    }
  }

  const std::uint8_t rights = position.castling_rights_ &
                              kCastlingMasks[square_index(from)] & kCastlingMasks[square_index(to)];
  if (rights != position.castling_rights_) {
    key ^= zobrist::castling[position.castling_rights_] ^ zobrist::castling[rights];
    position.castling_rights_ = rights;
  }

  const bool is_pawn = moving == Piece::WhitePawn || moving == Piece::BlackPawn;
  position.halfmove_clock_ = (is_pawn || captured != Piece::None) ? 0 : position.halfmove_clock_ + 1;
  ++position.plies_since_null_;
  position.fullmove_number_ += static_cast<int>(us);  // after Black's move
  position.side_to_move_ = opposite(us);
  position.key_ = key;

  undo.nnue_pushed = nnue::enabled();
  if (undo.nnue_pushed) {
    nnue::Delta delta;
    if (captured != Piece::None) {
      delta.remove(captured, captured_square);
    }
    delta.remove(moving, from);
    delta.add(placed, to);
    if (castle) {
      const RookMove rook_move = castling_rook(to);
      const Piece rook = make_piece(us, PieceType::Rook);
      delta.remove(rook, rook_move.from);
      delta.add(rook, rook_move.to);
    }
    nnue::push(position.nnue_state_, delta, position);
  }

  assert(position.verify() && "Inconsistent position after doMove");
}

void undoMove(Position& position, Move move, const Undo& undo) {
  const Square from = from_square(move);
  const Square to = to_square(move);
  const Color us = opposite(position.side_to_move_);

  if (promotion_piece(move) != PieceType::None) {
    position.remove_piece(to);
    position.put_piece(from, make_piece(us, PieceType::Pawn));
  } else {
    position.move_piece(to, from, position.piece_on(to));
  }
  if (undo.captured != Piece::None) {
    position.put_piece(undo.captured_square, undo.captured);
  }
  if (any_flag(move_flags(move), MoveFlags::Castle)) {
    const RookMove rook_move = castling_rook(to);
    position.move_piece(rook_move.to, rook_move.from, make_piece(us, PieceType::Rook));
  }

  position.side_to_move_ = us;
  position.fullmove_number_ -= static_cast<int>(us);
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
    position.key_ ^= zobrist::ep_file[square_index(position.ep_square_) & 7];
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
