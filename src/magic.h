#pragma once

#include "bitboard.h"

#include <array>
#include <cstdint>

#if defined(__BMI2__)
#include <immintrin.h>
#endif

namespace aurora::magic {

extern std::array<U64, 64> RookMagic;
extern std::array<U64, 64> BishopMagic;

// Each square's attack sets sit in one shared table, packed back to back. With
// BMI2 the index is the occupancy squeezed into the mask's bits (PEXT);
// otherwise it comes from the magic multiplication, which needs the same space.
struct Entry {
  Bitboard mask;
  U64 magic;
  const Bitboard* attacks;
  unsigned shift;
};

extern std::array<Entry, 64> RookEntries;
// Attacks on an empty board.
extern std::array<Bitboard, 64> RookRays;
extern std::array<Bitboard, 64> BishopRays;
extern std::array<Entry, 64> BishopEntries;

void init_magic();
bool initialized();

inline Bitboard lookup(const Entry& entry, Bitboard occ) {
#if defined(__BMI2__)
  return entry.attacks[_pext_u64(occ, entry.mask)];
#else
  return entry.attacks[((occ & entry.mask) * entry.magic) >> entry.shift];
#endif
}

inline Bitboard rookAttacks(int square, Bitboard occ) {
  return lookup(RookEntries[static_cast<std::size_t>(square)], occ);
}

inline Bitboard bishopAttacks(int square, Bitboard occ) {
  return lookup(BishopEntries[static_cast<std::size_t>(square)], occ);
}

inline Bitboard queenAttacks(int square, Bitboard occ) {
  return rookAttacks(square, occ) | bishopAttacks(square, occ);
}

}  // namespace aurora::magic
