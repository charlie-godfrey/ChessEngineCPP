#pragma once

#include "bitboard.h"
#include "move.h"
#include "nnue.h"
#include "types.h"
#include "zobrist.h"

#include <array>
#include <string>
#include <string_view>

namespace aurora {

struct Undo;

// Where the pawn stands that `us` takes en passant by moving to `ep`.
constexpr Square ep_captured_square(Color us, Square ep) {
  return static_cast<Square>(square_index(ep) + (us == Color::White ? -8 : 8));
}

class Position {
 public:
  Position();

  void set_startpos();

  // Returns false and leaves the position untouched if the FEN is malformed or
  // describes a board the engine cannot search: not exactly one king per side,
  // pawns on the first or last rank, more than 16 pieces for a side, or the side
  // that just moved still in check. Castling and en passant rights that the
  // pieces do not support are dropped rather than rejected.
  bool setFromFEN(std::string_view fen);
  std::string toFEN() const;

  // Checks the incremental state against a full recomputation.
  bool verify() const;

  bool isSquareAttacked(Square square, Color byColor) const {
    return isSquareAttacked(square, byColor, occ_all_);
  }
  bool isSquareAttacked(Square square, Color byColor, Bitboard occ) const;
  Bitboard attackersTo(Square square, Color byColor) const {
    return attackersTo(square, byColor, occ_all_);
  }
  // With an explicit occupancy, sliders see that board instead of the real one.
  Bitboard attackersTo(Square square, Color byColor, Bitboard occ) const;
  bool inCheck(Color color) const;

  // No sequence of legal moves can give mate: bare kings, a single minor piece,
  // or only bishops that all stand on one square colour.
  bool hasInsufficientMaterial() const;
  bool hasNonPawnMaterial(Color color) const;

  // Plays a legal move that will not be taken back.
  void apply_move(Move move);

  // `square` must be a real square, not Square::None.
  Piece piece_on(Square square) const { return piece_on_[square_index(square)]; }

  const Piece* board() const { return piece_on_.data(); }  // [square]

  Bitboard pieces(Color color, PieceType type) const {
    return by_piece_[static_cast<int>(color) * 6 + static_cast<int>(type)];
  }
  Bitboard pieces(Piece piece) const { return by_piece_[static_cast<int>(piece)]; }

  Bitboard occ(Color color) const { return occ_[static_cast<int>(color)]; }
  Bitboard occ_all() const { return occ_all_; }

  Color side_to_move() const { return side_to_move_; }
  std::uint8_t castling_rights() const { return castling_rights_; }
  // Only set when a pawn can really be taken en passant.
  Square ep_square() const { return ep_square_; }
  // Whether `us` has a pawn that may legally take en passant on `to`.
  bool canTakeEnPassant(Color us, Square to) const;
  int halfmove_clock() const { return halfmove_clock_; }
  int fullmove_number() const { return fullmove_number_; }
  // Moves played since the last null move or FEN; bounds repetition checks.
  int plies_since_null() const { return plies_since_null_; }

  ZobristKey key() const { return key_; }
  Square king_square(Color color) const { return king_sq_[static_cast<int>(color)]; }
  // Cached accumulators: filling them in does not change the position.
  nnue::NnueState& nnue_state() const { return nnue_state_; }

 private:
  static constexpr std::size_t kColors = 2;
  static constexpr std::size_t kPieceTypes = 6;

  // Indexed by Piece; the extra entry for Piece::None is never set.
  std::array<Bitboard, 13> by_piece_{};
  std::array<Bitboard, kColors> occ_{};
  Bitboard occ_all_ = 0;

  std::array<Piece, 64> piece_on_{};
  std::array<Square, 2> king_sq_{Square::None, Square::None};

  Color side_to_move_ = Color::White;
  std::uint8_t castling_rights_ = 0;
  Square ep_square_ = Square::None;
  int halfmove_clock_ = 0;
  int fullmove_number_ = 1;
  int plies_since_null_ = 0;
  ZobristKey key_ = 0;
  mutable nnue::NnueState nnue_state_{};

  void clear();
  bool parseFEN(std::string_view fen);

  // Both require a valid square, and respectively an empty and an occupied one.
  void put_piece(Square square, Piece piece) {
    const int sq = square_index(square);
    const Bitboard mask = 1ULL << sq;
    piece_on_[sq] = piece;
    by_piece_[static_cast<int>(piece)] |= mask;
    occ_[static_cast<int>(piece) >= 6] |= mask;
    occ_all_ |= mask;
    if (piece == Piece::WhiteKing || piece == Piece::BlackKing) {
      king_sq_[static_cast<int>(piece) >= 6] = square;
    }
  }
  void remove_piece(Square square) {
    const int sq = square_index(square);
    const Piece piece = piece_on_[sq];
    const Bitboard mask = ~(1ULL << sq);
    piece_on_[sq] = Piece::None;
    by_piece_[static_cast<int>(piece)] &= mask;
    occ_[static_cast<int>(piece) >= 6] &= mask;
    occ_all_ &= mask;
  }
  // Moves `piece` between two squares; `to` must be empty.
  void move_piece(Square from, Square to, Piece piece) {
    const Bitboard both = (1ULL << square_index(from)) | (1ULL << square_index(to));
    piece_on_[square_index(from)] = Piece::None;
    piece_on_[square_index(to)] = piece;
    by_piece_[static_cast<int>(piece)] ^= both;
    occ_[static_cast<int>(piece) >= 6] ^= both;
    occ_all_ ^= both;
    if (piece == Piece::WhiteKing || piece == Piece::BlackKing) {
      king_sq_[static_cast<int>(piece) >= 6] = to;
    }
  }

  ZobristKey compute_key() const;

  friend void doMove(Position& position, Move move, Undo& undo);
  friend void undoMove(Position& position, Move move, const Undo& undo);
  friend void doNullMove(Position& position, Undo& undo);
  friend void undoNullMove(Position& position, const Undo& undo);
};

}  // namespace aurora
