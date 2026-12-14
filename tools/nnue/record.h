#pragma once

#include "bitboard.h"
#include "nnue_format.h"
#include "position.h"

#include <array>
#include <cstdint>
#include <string>

namespace aurora::nnue_tools {

// One training position, always stored as if White were to move: for Black the
// board is flipped and the colours swapped. A data file is just an array of these.
struct Record {
  std::uint64_t occupied = 0;
  std::array<std::uint8_t, 16> pieces{};  // Two per byte, in square order.
  std::int16_t score = 0;                 // Centipawns for the side to move.
  std::array<std::uint8_t, 6> reserved{};
};
static_assert(sizeof(Record) == 32);

inline Record makeRecord(const Position& position, int score) {
  const int flip = position.side_to_move() == Color::White ? 0 : 56;
  Record record;
  record.score = static_cast<std::int16_t>(score);
  int count = 0;
  for (int square = 0; square < 64; ++square) {
    const Piece piece = position.piece_on(static_cast<Square>(square ^ flip));
    if (piece == Piece::None) continue;
    const bool own = color_of(piece) == position.side_to_move();
    const int code = (own ? 0 : 6) + static_cast<int>(piece_type_of(piece));
    record.occupied |= std::uint64_t{1} << square;
    record.pieces[count / 2] |= static_cast<std::uint8_t>(code << (count % 2 * 4));
    ++count;
  }
  return record;
}

// Calls visit(code, square) for every piece; codes 0-5 belong to the side to move.
template <class Visit>
void forEachPiece(const Record& record, Visit visit) {
  Bitboard occupied = record.occupied;
  for (int i = 0; occupied; ++i) {
    const int square = pop_lsb(occupied);
    visit(record.pieces[i / 2] >> (i % 2 * 4) & 15, square);
  }
}

struct Features {
  std::array<std::array<std::uint16_t, 32>, 2> index;  // [own view, opponent's view]
  int count = 0;
  int kind = 0;  // nnue::positionKind()
};

// Side 0 is the side to move, which a record always shows as White.
inline Features featuresOf(const Record& record) {
  int kings[2] = {0, 0};
  bool queens[2] = {false, false};
  int officers[2] = {0, 0};
  std::uint64_t pawns = 0;
  forEachPiece(record, [&](int code, int square) {
    const int type = code % 6;
    if (type == 5) kings[code / 6] = square;
    if (type == 4) queens[code / 6] = true;
    if (type == 0) pawns |= std::uint64_t{1} << square;
    if (type >= 1 && type <= 4) ++officers[code / 6];
  });
  const int views[2] = {nnue::kingView(0, kings[0]), nnue::kingView(1, kings[1])};
  Features features;
  forEachPiece(record, [&](int code, int square) {
    for (int side = 0; side < 2; ++side) {
      features.index[side][features.count] = static_cast<std::uint16_t>(
          nnue::featureIndex(side, views[side], code / 6, code % 6, square));
    }
    ++features.count;
  });
  features.kind = nnue::positionKind(features.count, queens[0], queens[1],
                                     nnue::pawnLayout(pawns),
                                     std::max(officers[0], officers[1]) >= 2);
  return features;
}

inline std::string fenOf(const Record& record) {
  std::array<char, 64> board;
  board.fill(' ');
  forEachPiece(record, [&](int code, int square) { board[square] = "PNBRQKpnbrqk"[code]; });
  std::string fen;
  for (int rank = 7; rank >= 0; --rank) {
    int empty = 0;
    for (int file = 0; file < 8; ++file) {
      const char piece = board[rank * 8 + file];
      if (piece == ' ') {
        ++empty;
        continue;
      }
      if (empty) fen += static_cast<char>('0' + empty);
      empty = 0;
      fen += piece;
    }
    if (empty) fen += static_cast<char>('0' + empty);
    if (rank) fen += '/';
  }
  return fen + " w - - 0 1";
}

}  // namespace aurora::nnue_tools
