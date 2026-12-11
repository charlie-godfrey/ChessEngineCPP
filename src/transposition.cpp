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

TranspositionTable::Contents TranspositionTable::read(const Slot& slot) {
  const std::uint32_t check = slot.check.load(std::memory_order_relaxed);
  const std::uint32_t move = slot.move.load(std::memory_order_relaxed);
  const std::uint32_t data = slot.data.load(std::memory_order_relaxed);
  return {check ^ move ^ data,
          move,
          static_cast<std::int16_t>(data & 0xffff),
          static_cast<std::int8_t>(data >> 16 & 0xff),
          static_cast<BoundType>(data >> 24 & 3),
          static_cast<std::uint8_t>(data >> 26)};
}

void TranspositionTable::write(Slot& slot, const Contents& contents) {
  const std::uint32_t data = static_cast<std::uint16_t>(contents.score) |
                             static_cast<std::uint32_t>(static_cast<std::uint8_t>(contents.depth)) << 16 |
                             static_cast<std::uint32_t>(contents.bound) << 24 |
                             static_cast<std::uint32_t>(contents.generation) << 26;
  slot.check.store(contents.key_high ^ contents.best_move ^ data, std::memory_order_relaxed);
  slot.move.store(contents.best_move, std::memory_order_relaxed);
  slot.data.store(data, std::memory_order_relaxed);
}

bool TranspositionTable::probe(ZobristKey key, TTEntry& entry) const {
  const std::uint32_t key_high = high_half(key);
  for (const Slot& slot : buckets_[key & index_mask_].slots) {
    const Contents found = read(slot);
    if (found.key_high == key_high && found.bound != BoundType::None) {
      entry = {found.best_move, found.score, found.depth, found.bound};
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
    Contents old = read(slot);
    if (old.bound == BoundType::None) {
      target = &slot;
      break;
    }

    // Same position: never let a shallower result (such as one from quiescence)
    // replace a deeper one, or a missing move replace a known one.
    if (old.key_high == key_high) {
      if (bestMove == kNullMove) {
        bestMove = old.best_move;
      }
      if (depth < old.depth) {
        old.best_move = bestMove;
        write(slot, old);
        return;
      }
      target = &slot;
      break;
    }

    // Otherwise evict old entries first, then shallow ones.
    int value = old.depth * 4;
    if (old.generation == generation_) value += 256;
    if (old.bound == BoundType::Exact) value += 128;
    if (value < lowest_value) {
      lowest_value = value;
      target = &slot;
    }
  }

  write(*target, {key_high, bestMove, static_cast<std::int16_t>(std::clamp(score, -32000, 32000)),
                  static_cast<std::int8_t>(std::clamp(depth, -127, 127)), bound, generation_});
}

void TranspositionTable::clear() {
  for (std::size_t i = 0; i < num_buckets_; ++i) {
    for (Slot& slot : buckets_[i].slots) {
      slot.check.store(0, std::memory_order_relaxed);
      slot.move.store(kNullMove, std::memory_order_relaxed);
      slot.data.store(0, std::memory_order_relaxed);
    }
  }
  generation_ = 0;
}

int TranspositionTable::hashfull() const {
  const std::size_t sample = std::min<std::size_t>(num_buckets_, 200);
  std::size_t used = 0;
  for (std::size_t i = 0; i < sample; ++i) {
    for (const Slot& slot : buckets_[i].slots) {
      const Contents found = read(slot);
      used += found.bound != BoundType::None && found.generation == generation_;
    }
  }
  return static_cast<int>(used * 1000 / (sample * kBucketSize));
}

}  // namespace aurora
