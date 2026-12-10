#include "transposition.h"

#include <algorithm>
#include <climits>

namespace aurora {

namespace {

constexpr std::uint32_t high_half(ZobristKey key) {
  return static_cast<std::uint32_t>(key >> 32);
}

}  // namespace

TranspositionTable::TranspositionTable() {
  resize(64);
}

TranspositionTable::~TranspositionTable() = default;

void TranspositionTable::resize(std::size_t mb) {
  const std::size_t wanted = mb * 1024 * 1024 / sizeof(Bucket);
  std::size_t buckets = 1;
  while (buckets * 2 <= wanted) {
    buckets *= 2;
  }
  // Free the old table first so a resize never needs both in memory.
  buckets_.reset();
  buckets_ = std::make_unique<Bucket[]>(buckets);
  num_buckets_ = buckets;
  index_mask_ = buckets - 1;
  generation_ = 0;
}

bool TranspositionTable::probe(ZobristKey key, TTEntry& entry) const {
  const std::uint32_t key_high = high_half(key);
  for (const Slot& slot : buckets_[key & index_mask_].slots) {
    if (slot.key_high == key_high && slot.bound() != BoundType::None) {
      entry = {slot.best_move, slot.score, slot.depth, slot.bound()};
      return true;
    }
  }
  return false;
}

void TranspositionTable::store(ZobristKey key, Move bestMove, int score, int depth,
                               BoundType bound) {
  const std::uint32_t key_high = high_half(key);
  Slot* target = nullptr;
  int lowest_value = INT_MAX;

  for (Slot& slot : buckets_[key & index_mask_].slots) {
    if (slot.bound() == BoundType::None) {
      target = &slot;
      break;
    }

    // Same position: never let a shallower result (such as one from quiescence)
    // replace a deeper one, or a missing move replace a known one.
    if (slot.key_high == key_high) {
      if (bestMove == kNullMove) {
        bestMove = slot.best_move;
      }
      if (depth < slot.depth) {
        slot.best_move = bestMove;
        return;
      }
      target = &slot;
      break;
    }

    // Otherwise evict old entries first, then shallow ones.
    int value = slot.depth * 4;
    if (slot.generation() == generation_) value += 256;
    if (slot.bound() == BoundType::Exact) value += 128;
    if (value < lowest_value) {
      lowest_value = value;
      target = &slot;
    }
  }

  target->key_high = key_high;
  target->best_move = bestMove;
  target->score = static_cast<std::int16_t>(std::clamp(score, -32000, 32000));
  target->depth = static_cast<std::int8_t>(std::clamp(depth, -127, 127));
  target->bound_and_generation =
      static_cast<std::uint8_t>(static_cast<int>(bound) | (generation_ << 2));
}

void TranspositionTable::clear() {
  std::fill_n(buckets_.get(), num_buckets_, Bucket{});
  generation_ = 0;
}

int TranspositionTable::hashfull() const {
  const std::size_t sample = std::min<std::size_t>(num_buckets_, 200);
  std::size_t used = 0;
  for (std::size_t i = 0; i < sample; ++i) {
    for (const Slot& slot : buckets_[i].slots) {
      used += slot.bound() != BoundType::None && slot.generation() == generation_;
    }
  }
  return static_cast<int>(used * 1000 / (sample * kBucketSize));
}

}  // namespace aurora
