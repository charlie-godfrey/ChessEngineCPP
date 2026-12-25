#pragma once

#include "zobrist.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace aurora {

// The network's scores of the positions a search saw lately. The search often comes
// back to a position it left at once on the evaluation alone, without a result worth a
// place in the hash table, and would run the network again: about one evaluation in four.
//
// Each search thread has its own, so nothing here is shared. A score depends only on the
// position and the network, never on the search, so keeping one cannot change a result.
class EvalCache {
 public:
  static constexpr int kMiss = std::numeric_limits<std::int16_t>::min();

  EvalCache() : entries_(kSize, kEmpty) {}

  // The score stored for this position, or kMiss.
  int find(ZobristKey key) const {
    const std::uint64_t entry = entries_[key & (kSize - 1)];
    return (entry ^ key) >> 16 == 0 ? static_cast<std::int16_t>(entry & 0xffff) : kMiss;
  }
  // `score` must fit in 16 bits and not be kMiss.
  void store(ZobristKey key, int score) {
    entries_[key & (kSize - 1)] = (key & ~std::uint64_t{0xffff}) | static_cast<std::uint16_t>(score);
  }
  void prefetch(ZobristKey key) const {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&entries_[key & (kSize - 1)]);
#else
    (void)key;
#endif
  }
  void clear() { std::fill(entries_.begin(), entries_.end(), kEmpty); }

 private:
  // The low 16 bits of the key pick the entry and the other 48 are stored in it, next to
  // the score, so a match is a match of the whole key.
  static constexpr std::size_t kSize = std::size_t{1} << 16;
  static constexpr std::uint64_t kEmpty = static_cast<std::uint16_t>(kMiss);

  std::vector<std::uint64_t> entries_;
};

}  // namespace aurora
