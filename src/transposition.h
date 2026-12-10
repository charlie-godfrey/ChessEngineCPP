#pragma once

#include "move.h"
#include "types.h"
#include "zobrist.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace aurora {

enum class BoundType : std::uint8_t {
  None = 0,
  Lower = 1,
  Upper = 2,
  Exact = 3
};

// What a probe returns.
struct TTEntry {
  Move bestMove = kNullMove;
  std::int16_t score = 0;
  std::int8_t depth = 0;
  BoundType bound = BoundType::None;
};

class TranspositionTable {
 public:
  TranspositionTable();
  ~TranspositionTable();

  bool probe(ZobristKey key, TTEntry& entry) const;
  void store(ZobristKey key, Move bestMove, int score, int depth, BoundType bound);
  void prefetch(ZobristKey key) const {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&buckets_[key & index_mask_]);
#else
    (void)key;
#endif
  }

  void clear();
  void newSearch() { generation_ = (generation_ + 1) & kGenerationMask; }
  void resize(std::size_t mb);
  std::size_t size() const { return num_buckets_; }
  // Share of sampled entries written by the current search, in permille.
  int hashfull() const;

 private:
  static constexpr int kBucketSize = 5;
  static constexpr std::uint8_t kGenerationMask = 63;

  // The low key bits pick the bucket, so the stored high half is independent of
  // them. The rare false match is harmless for the move: the search only plays a
  // hash move it finds in the legal move list.
  struct Slot {
    std::uint32_t key_high = 0;
    Move best_move = kNullMove;
    std::int16_t score = 0;
    std::int8_t depth = 0;
    std::uint8_t bound_and_generation = 0;

    BoundType bound() const { return static_cast<BoundType>(bound_and_generation & 3); }
    std::uint8_t generation() const { return bound_and_generation >> 2; }
  };

  // One cache line.
  struct alignas(64) Bucket {
    Slot slots[kBucketSize];
  };
  static_assert(sizeof(Slot) == 12);
  static_assert(sizeof(Bucket) == 64);

  std::unique_ptr<Bucket[]> buckets_;
  std::size_t num_buckets_ = 0;
  std::size_t index_mask_ = 0;
  std::uint8_t generation_ = 0;
};

}  // namespace aurora
