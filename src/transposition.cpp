#include "transposition.h"

#include <algorithm>
#include <climits>
#include <memory>

namespace aurora {

namespace {

constexpr std::uint16_t key_check(ZobristKey key) {
  return static_cast<std::uint16_t>(key >> 48);
}

// 16 bits that depend on all of the other two words of a slot.
constexpr std::uint32_t mixed(std::uint32_t move, std::uint32_t data) {
  return (move * 0x9e3779b1u + data * 0x85ebca6bu) >> 16;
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
  Bucket* memory = static_cast<Bucket*>(allocateLargePages(buckets * sizeof(Bucket)));
  std::uninitialized_value_construct_n(memory, buckets);
  buckets_.reset(memory);
  num_buckets_ = buckets;
  index_mask_ = buckets - 1;
  generation_ = 0;
}

TranspositionTable::Contents TranspositionTable::read(const Slot& slot) {
  const std::uint32_t check = slot.check.load(std::memory_order_relaxed);
  const std::uint32_t move = slot.move.load(std::memory_order_relaxed);
  const std::uint32_t data = slot.data.load(std::memory_order_relaxed);
  const std::uint32_t first = check ^ mixed(move, data);
  return {static_cast<std::uint16_t>(first & 0xffff),
          static_cast<std::int16_t>(first >> 16),
          move,
          static_cast<std::int16_t>(data & 0xffff),
          static_cast<std::int8_t>(data >> 16 & 0xff),
          static_cast<BoundType>(data >> 24 & 3),
          static_cast<std::uint8_t>(data >> 26 & 31),
          (data >> 31) != 0};
}

void TranspositionTable::write(Slot& slot, const Contents& contents) {
  const std::uint32_t data = static_cast<std::uint16_t>(contents.score) |
                             static_cast<std::uint32_t>(static_cast<std::uint8_t>(contents.depth)) << 16 |
                             static_cast<std::uint32_t>(contents.bound) << 24 |
                             static_cast<std::uint32_t>(contents.generation & 31) << 26 |
                             static_cast<std::uint32_t>(contents.pv) << 31;
  const std::uint32_t first =
      contents.key_check | static_cast<std::uint32_t>(static_cast<std::uint16_t>(contents.eval)) << 16;
  slot.check.store(first ^ mixed(contents.best_move, data), std::memory_order_relaxed);
  slot.move.store(contents.best_move, std::memory_order_relaxed);
  slot.data.store(data, std::memory_order_relaxed);
}

bool TranspositionTable::probe(ZobristKey key, TTEntry& entry) const {
  const std::uint16_t check = key_check(key);
  for (const Slot& slot : buckets_[key & index_mask_].slots) {
    const Contents found = read(slot);
    if (found.key_check == check && found.bound != BoundType::None) {
      entry = {found.best_move, found.score, found.depth, found.bound, found.eval, found.pv};
      return true;
    }
  }
  return false;
}

void TranspositionTable::store(ZobristKey key, Move bestMove, int score, int depth,
                               BoundType bound, int eval, bool pv) {
  const std::uint16_t check = key_check(key);
  Slot* target = nullptr;
  int lowest_value = INT_MAX;

  for (Slot& slot : buckets_[key & index_mask_].slots) {
    Contents old = read(slot);
    if (old.bound == BoundType::None) {
      target = &slot;
      break;
    }

    // Same position: never let a shallower result (such as one from quiescence)
    // replace a deeper one, or a missing move replace a known one. With a replace margin
    // it may, if it is not much shallower, is exact, or the other is from an earlier search.
    if (old.key_check == check) {
      if (bestMove == kNullMove) {
        bestMove = old.best_move;
      }
      if (eval == kNoEval) {
        eval = old.eval;
      }
      const bool renew = replace_margin_ != 0 && bound != BoundType::None &&
                         (bound == BoundType::Exact || old.generation != generation_ ||
                          depth + replace_margin_ + (pv ? 2 : 0) > old.depth);
      if (depth < old.depth && !renew) {
        old.best_move = bestMove;
        old.eval = static_cast<std::int16_t>(eval);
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

  write(*target, {check, static_cast<std::int16_t>(std::clamp(eval, -32768, 32767)), bestMove, static_cast<std::int16_t>(std::clamp(score, -32000, 32000)),
                  static_cast<std::int8_t>(std::clamp(depth, -127, 127)), bound, generation_, pv});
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
