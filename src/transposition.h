#pragma once

#include "large_pages.h"
#include "move.h"
#include "types.h"
#include "zobrist.h"

#include <atomic>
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

// Marks an entry without a stored evaluation.
constexpr int kNoEval = -32768;

// What a probe returns.
struct TTEntry {
  Move bestMove = kNullMove;
  std::int16_t score = 0;
  std::int8_t depth = 0;
  BoundType bound = BoundType::None;
  std::int16_t eval = kNoEval;  // The static evaluation, before any correction.
  bool pv = false;              // Stored by a PV node, or by a line that was one (ttPv).
};

// probe() and store() may be called from several threads at once, nothing else.
class TranspositionTable {
 public:
  TranspositionTable();
  ~TranspositionTable();

  bool probe(ZobristKey key, TTEntry& entry) const;
  void store(ZobristKey key, Move bestMove, int score, int depth, BoundType bound,
             int eval = kNoEval, bool pv = false);
  void prefetch(ZobristKey key) const {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&buckets_[key & index_mask_]);
#else
    (void)key;
#endif
  }

  void clear();
  // See SearchParams::tt_replace. Not while a search is running.
  void setReplaceMargin(int margin) { replace_margin_ = margin; }
  void newSearch() { generation_ = (generation_ + 1) & kGenerationMask; }
  void resize(std::size_t mb);
  std::size_t size() const { return num_buckets_; }
  // Share of sampled entries written by the current search, in permille.
  int hashfull() const;

 private:
  static constexpr int kBucketSize = 5;
  static constexpr std::uint8_t kGenerationMask = 31;

  // The low key bits pick the bucket, and 16 of the high bits are stored, so a
  // match checks at least 34 bits with the smallest table. The rare false match is
  // harmless for the move: the search only plays a hash move it finds in the legal
  // move list.
  //
  // Several threads read and write slots without locks. The key is stored combined with
  // 16 bits mixed from the rest, so a slot that is half one entry and half another matches
  // neither, except by chance. The evaluation shares a word with the key and is never torn.
  struct Slot {
    std::atomic<std::uint32_t> check{0};  // key check and evaluation, 16 bits each
    std::atomic<std::uint32_t> move{kNullMove};
    std::atomic<std::uint32_t> data{0};  // score, depth, bound, generation and pv
  };
  struct Contents {
    std::uint16_t key_check;
    std::int16_t eval;
    Move best_move;
    std::int16_t score;
    std::int8_t depth;
    BoundType bound;
    std::uint8_t generation;
    bool pv;
  };
  static Contents read(const Slot& slot);
  static void write(Slot& slot, const Contents& contents);

  // One cache line.
  struct alignas(64) Bucket {
    Slot slots[kBucketSize];
  };
  static_assert(sizeof(Slot) == 12);
  static_assert(sizeof(Bucket) == 64);
  static_assert(std::atomic<std::uint32_t>::is_always_lock_free);

  LargePagePtr<Bucket[]> buckets_;
  std::size_t num_buckets_ = 0;
  std::size_t index_mask_ = 0;
  std::uint8_t generation_ = 0;
  int replace_margin_ = 0;
};

}  // namespace aurora
