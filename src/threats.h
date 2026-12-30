#pragma once

// Threat inputs of the network: one for every piece that attacks another, of either
// colour, counting the squares it really reaches. The set and its order are those of
// `Threats` in bullet's examples/advanced/inputs.rs (MIT licence, Copyright (c) 2023
// Jamie Whiting), so that the trainer and the engine agree.
#include "attacks.h"
#include "bitboard.h"
#include "magic.h"
#include "nnue_format.h"
#include "position.h"

#include <array>
#include <bit>
#include <cstdint>

namespace aurora::nnue {

// A threat as from << 14 | to << 8 | attacker << 4 | victim, pieces being 0-11.
constexpr std::uint32_t threatKey(int from, int to, int attacker, int victim) {
  return static_cast<std::uint32_t>(from << 14 | to << 8 | attacker << 4 | victim);
}

struct ThreatTables {
  // For knight, bishop, rook and queen: attacks on an empty board from lower squares,
  // and, for each target square, how many attacked squares come before it.
  std::array<std::array<std::uint16_t, 64>, 4> first{};
  std::array<std::array<std::array<std::uint8_t, 64>, 64>, 4> before{};
  std::array<int, 4> count{};
  std::array<int, 5> offset{};
  // Which victims count for each attacker type, and as which number (-1: none).
  static constexpr int kPieces[5] = {2, 5, 4, 4, 5};
  static constexpr int kVictim[5][6] = {
      {-1, 0, -1, 1, -1, -1}, {0, 1, 2, 3, 4, -1}, {0, 1, 2, 3, -1, -1},
      {0, 1, 2, 3, -1, -1},   {0, 1, 2, 3, 4, -1}};

  constexpr ThreatTables() {
    for (int t = 0; t < 4; ++t) {
      int sum = 0;
      for (int from = 0; from < 64; ++from) {
        first[t][from] = static_cast<std::uint16_t>(sum);
        int n = 0;
        for (int to = 0; to < 64; ++to) {
          before[t][from][to] = static_cast<std::uint8_t>(n);
          const int f = (from & 7) - (to & 7), r = (from >> 3) - (to >> 3);
          const int af = f < 0 ? -f : f, ar = r < 0 ? -r : r;
          const bool diagonal = af == ar && af != 0, straight = (af == 0) != (ar == 0);
          const bool hit = t == 0 ? af * ar == 2 : t == 1 ? diagonal : t == 2 ? straight : diagonal || straight;
          n += hit;
        }
        sum += n;
      }
      count[t] = sum;
    }
    offset[0] = 4 * 84;
    for (int t = 0; t < 4; ++t) offset[t + 1] = offset[t] + 2 * kPieces[t + 1] * count[t];
  }
};
inline constexpr ThreatTables kThreat;
static_assert(2 * kThreat.offset[4] == kThreatFeatures);

// The input a threat is for one side's view, or -1 if it has none: two pieces of one
// type attack each other, so only the threat from the higher square counts.
// `flip` turns the board as that side sees it: 56 for Black, and 7 with its king on e-h.
inline int threatIndex(std::uint32_t key, int perspective, int flip) {
  const int from = static_cast<int>(key >> 14) ^ flip;
  const int to = static_cast<int>(key >> 8 & 63) ^ flip;
  const int attacker = key >> 4 & 15, victim = key & 15;
  const int type = attacker % 6, target = victim % 6;
  const int side = (attacker >= 6) != (perspective == 1);
  const int other = (victim >= 6) != (perspective == 1);
  const int base = side * kThreat.offset[4];
  const int slot = ThreatTables::kVictim[type][target] + other * ThreatTables::kPieces[type];
  if (type == 0) {
    const int step = to > from ? to - from : from - to;
    const int right = step == (to > from ? 7 : 9) ? 0 : 1;
    return base + slot * 84 + (from / 8 - 1) * 14 + 2 * (from % 8) + right - 1;
  }
  if (type == target && to > from) return -1;
  const int t = type - 1;
  return base + kThreat.offset[t] + slot * kThreat.count[t] + kThreat.first[t][from] + kThreat.before[t][from][to];
}

// threatIndex() by lookup, for speed: base + first + before.
struct ThreatLookup {
  static constexpr int kNone = -(1 << 20);  // Any sum with this is negative.
  // [perspective][to > from][attacker << 4 | victim]
  std::array<std::array<std::array<std::int32_t, 256>, 2>, 2> base{};
  std::array<std::array<std::int16_t, 64>, 12> first{};                   // [attacker][from]
  std::array<std::array<std::array<std::uint8_t, 64>, 64>, 5> before{};  // [type][from][to]
  std::array<std::uint8_t, 12> type{};

  ThreatLookup() {
    for (int a = 0; a < 12; ++a) {
      const int t = a % 6;
      type[static_cast<std::size_t>(a)] = static_cast<std::uint8_t>(t == 5 ? 0 : t);
      for (int from = 0; from < 64 && t < 5; ++from) {
        first[a][from] = static_cast<std::int16_t>(t == 0 ? (from / 8 - 1) * 14 + 2 * (from % 8) - 1 : kThreat.first[t - 1][from]);
        for (int to = 0; to < 64; ++to) {
          const int step = to > from ? to - from : from - to;
          before[t][from][to] = t == 0 ? step != (to > from ? 7 : 9) : kThreat.before[t - 1][from][to];
        }
      }
      for (int v = 0; v < 16; ++v) {
        for (int p = 0; p < 2; ++p) {
          const int slot = t < 5 && v < 12 ? ThreatTables::kVictim[t][v % 6] : -1;
          int value = kNone;
          if (slot >= 0) {
            const int number = slot + ((v >= 6) != (p == 1)) * ThreatTables::kPieces[t];
            value = ((a >= 6) != (p == 1)) * kThreat.offset[4] +
                    (t == 0 ? number * 84 : kThreat.offset[t - 1] + number * kThreat.count[t - 1]);
          }
          base[p][0][a << 4 | v] = value;
          base[p][1][a << 4 | v] = t == v % 6 && t != 0 ? kNone : value;
        }
      }
    }
  }

  int operator()(std::uint32_t key, int perspective, int flip) const {
    const std::uint32_t from = (key >> 14) ^ static_cast<std::uint32_t>(flip);
    const std::uint32_t to = (key >> 8 & 63) ^ static_cast<std::uint32_t>(flip);
    const std::uint32_t attacker = key >> 4 & 15;
    return base[static_cast<std::size_t>(perspective)][to > from][key & 255] + first[attacker][from] + before[type[attacker]][from][to];
  }
};
inline const ThreatLookup kThreatLookup;

// The squares a piece attacks and, among them, the pieces that count as its victims.
struct ThreatBoard {
  const std::uint8_t* piece;  // [square], as Piece
  Bitboard occ;               // Everything on the board,
  Bitboard no_king;           // all but kings,
  Bitboard no_king_queen;     // all but kings and queens,
  Bitboard for_pawns;         // knights and rooks.

  Bitboard victims(int from) const {
    constexpr Bitboard kNotA = 0xfefefefefefefefeull, kNotH = 0x7f7f7f7f7f7f7f7full;
    const Bitboard bit = Bitboard{1} << from;
    switch (piece[from]) {
      case 0: return for_pawns & ((bit & kNotA) << 7 | (bit & kNotH) << 9);
      case 6: return for_pawns & ((bit & kNotA) >> 9 | (bit & kNotH) >> 7);
      case 1: case 7: return no_king & attacks::KnightAtt[static_cast<std::size_t>(from)];
      case 2: case 8: return no_king_queen & magic::bishopAttacks(from, occ);
      case 3: case 9: return no_king_queen & magic::rookAttacks(from, occ);
      case 4: case 10: return no_king & magic::queenAttacks(from, occ);
      default: return 0;  // Kings and empty squares.
    }
  }
};

inline int addThreats(std::uint32_t* keys, int n, const ThreatBoard& board, int from, Bitboard hits) {
  while (hits) {
    const int to = pop_lsb(hits);
    keys[n++] = threatKey(from, to, board.piece[from], board.piece[to]);
  }
  return n;
}

// Every threat on the board.
inline int listThreats(const ThreatBoard& board, std::uint32_t* keys) {
  int n = 0;
  for (Bitboard from = board.no_king; from;) {
    const int square = pop_lsb(from);
    n = addThreats(keys, n, board, square, board.victims(square));
  }
  return n;
}

// Where the pieces of a board are.
struct PieceKinds {
  Bitboard white_pawns, black_pawns, knights, bishops, rooks, queens;

  explicit PieceKinds(const Position& position) {
    const auto both = [&](PieceType type) {
      return position.pieces(Color::White, type) | position.pieces(Color::Black, type);
    };
    white_pawns = position.pieces(Color::White, PieceType::Pawn);
    black_pawns = position.pieces(Color::Black, PieceType::Pawn);
    knights = both(PieceType::Knight);
    bishops = both(PieceType::Bishop);
    rooks = both(PieceType::Rook);
    queens = both(PieceType::Queen);
  }
};

// The threats that differ between two boards, given the squares that do. `kinds` is of `now`.
inline void compareThreats(const ThreatBoard& before, const ThreatBoard& now, const PieceKinds& kinds, Bitboard changed,
                           std::uint32_t* added, int& added_count, std::uint32_t* removed, int& removed_count) {
  // Pieces elsewhere that attack a changed square on either board: a victim of theirs may
  // have come or gone there, or their line may have been opened or closed.
  Bitboard diagonal = 0, straight = 0, jumps = 0, pawns_below = 0, pawns_above = 0;
  constexpr Bitboard kNotA = 0xfefefefefefefefeull, kNotH = 0x7f7f7f7f7f7f7f7full;
  for (Bitboard rest = changed; rest;) {
    const int square = pop_lsb(rest);
    diagonal |= magic::bishopAttacks(square, before.occ) | magic::bishopAttacks(square, now.occ);
    straight |= magic::rookAttacks(square, before.occ) | magic::rookAttacks(square, now.occ);
    jumps |= attacks::KnightAtt[static_cast<std::size_t>(square)];
  }
  // Pawns count only against knights and rooks.
  const Bitboard targets = changed & (before.for_pawns | now.for_pawns);
  pawns_below = (targets >> 7 & kNotA) | (targets >> 9 & kNotH);
  pawns_above = (targets << 7 & kNotH) | (targets << 9 & kNotA);
  const Bitboard still = now.no_king & ~changed;
  // One kind of piece at a time, so that the processor can foresee what comes next.
  const auto each = [&](Bitboard pieces, auto attacked_by) {
    for (; pieces; pieces &= pieces - 1) {
      const int square = lsb_index(pieces);
      const Bitboard a = attacked_by(before, square), b = attacked_by(now, square);
      removed_count = addThreats(removed, removed_count, before, square, a & (~b | changed));
      added_count = addThreats(added, added_count, now, square, b & (~a | changed));
    }
  };
  const auto any = [](const ThreatBoard& board, int square) { return board.victims(square); };
  if (const Bitboard pawns = still & ((kinds.white_pawns & pawns_below) | (kinds.black_pawns & pawns_above))) each(pawns, any);
  each(still & kinds.knights & jumps, [](const ThreatBoard& board, int square) {
    return board.no_king & attacks::KnightAtt[static_cast<std::size_t>(square)];
  });
  each(still & kinds.bishops & diagonal, [](const ThreatBoard& board, int square) {
    return board.no_king_queen & magic::bishopAttacks(square, board.occ);
  });
  each(still & kinds.rooks & straight, [](const ThreatBoard& board, int square) {
    return board.no_king_queen & magic::rookAttacks(square, board.occ);
  });
  each(still & kinds.queens & (diagonal | straight), [](const ThreatBoard& board, int square) {
    return board.no_king & magic::queenAttacks(square, board.occ);
  });
  for (Bitboard rest = changed; rest;) {
    const int square = pop_lsb(rest);
    removed_count = addThreats(removed, removed_count, before, square, before.victims(square));
    added_count = addThreats(added, added_count, now, square, now.victims(square));
  }
}

}  // namespace aurora::nnue
