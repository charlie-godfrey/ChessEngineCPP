#include "nnue.h"

#include "bitboard.h"
#include "large_pages.h"
#include "position.h"
#if AURORA_NNUE_THREAT_DIM > 0
#include "threats.h"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <istream>
#include <memory>
#include <sstream>
#include <utility>
#include <vector>

#if defined(__SSE2__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define AURORA_NEON  // 64-bit ARM: phones, newer Macs, Raspberry Pi. Same results as AVX2.
#endif

// The faster first layer, addPairs(), needs one of the two.
#if (defined(__AVX2__) || defined(AURORA_NEON)) && AURORA_NNUE_THREAT_DIM > 0
#define AURORA_ADD_PAIRS
#endif

namespace aurora::nnue {

namespace {

using Side = std::array<std::int16_t, kAccDim>;

using Units = std::array<float, kHidden>;
using UnitWeights = std::array<std::int16_t, kHidden>;  // Times kQH.

struct Network {
  alignas(64) std::array<Side, kFeatureDim> feature_weights;
  alignas(64) Side feature_bias;
  // [head][input][unit]: inputs are the own side's kAccDim / 2 activations, then
  // the opponent's. Kept input by input so that a zero activation costs nothing.
  alignas(64) std::array<std::array<UnitWeights, kAccDim>, kOutputBuckets> hidden_weights;
  // The same weights for two inputs at a time: [head][input / 2][unit][input % 2].
  alignas(64) std::array<std::array<std::array<std::int16_t, 2 * kHidden>, kAccDim / 2>, kOutputBuckets> hidden_pairs;
  std::array<std::array<float, kHidden>, kOutputBuckets> hidden_bias;
  // [head][input][unit]: turned around from the file's [head][unit][input], so that
  // an input of zero, which most are, costs nothing.
  alignas(64) std::array<std::array<std::array<float, kL2>, kL2Inputs>, kOutputBuckets> l2_weights;
  std::array<std::array<float, kL2>, kOutputBuckets> l2_bias;
  std::array<std::array<float, kL2>, kOutputBuckets> output_weights;
  std::array<float, kOutputBuckets> output_bias;
  std::array<std::uint8_t, kPositionKinds> head;  // Output head of each kind of position.
  // Inputs addActive() may sum in int32 before converting: as many as this
  // network's largest hidden weight allows without overflow (at least 2).
  int flush_inputs = 2;
  // Pairs of inputs addPairs() may sum in int32, whichever they are. Usually all of them.
  int safe_pairs = 0;
#if AURORA_NNUE_THREAT_DIM > 0
  alignas(64) std::array<std::array<std::int8_t, kThreatDim>, kThreatFeatures> threat_weights;
#endif
};

// Far beyond any real evaluation, and safely below the mate scores.
constexpr int kMaxScore = 20000;

bool g_enabled = false;
LargePagePtr<const Network> g_network;
std::uint32_t g_network_id = 0;  // Bumped by every successful load; 0 = none.

const Side& weights_for(int perspective, int view, Piece piece, Square square) {
  return g_network->feature_weights[featureIndex(
      perspective, view, static_cast<int>(color_of(piece)), static_cast<int>(piece_type_of(piece)),
      square_index(square))];
}

int view_of(const Position& position, int perspective) {
  return kingView(perspective, square_index(position.king_square(static_cast<Color>(perspective))));
}

#if defined(AURORA_NEON)
// Bit k is the lowest bit of byte k, for 64 bytes that are each all ones or all zeros.
std::uint64_t moveMask(uint8x16_t a, uint8x16_t b, uint8x16_t c, uint8x16_t d) {
  const uint8x16_t bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL));
  const uint8x16_t low = vpaddq_u8(vandq_u8(a, bit), vandq_u8(b, bit));
  const uint8x16_t high = vpaddq_u8(vandq_u8(c, bit), vandq_u8(d, bit));
  const uint8x16_t all = vpaddq_u8(low, high);
  return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(all, all)), 0);
}
#endif

// dst = src + the sum of `adds` - the sum of `subs`, a block at a time so that each
// value is loaded and stored once however many pieces change. int16 arithmetic
// wraps, so the result does not depend on the order. dst may be src.
void update(const std::int16_t* src, std::int16_t* dst, const std::int16_t* const* adds,
            int add_count, const std::int16_t* const* subs, int sub_count) {
#if defined(__AVX2__)
  constexpr int kRegs = 16;
  constexpr int kBlock = kRegs * 16;
  static_assert(kAccDim % kBlock == 0);
  const auto at = [](const std::int16_t* p) { return reinterpret_cast<const __m256i*>(p); };
  for (int b = 0; b < kAccDim; b += kBlock) {
    __m256i r[kRegs];
    for (int k = 0; k < kRegs; ++k) r[k] = _mm256_loadu_si256(at(src + b + 16 * k));
    for (int a = 0; a < add_count; ++a) {
      for (int k = 0; k < kRegs; ++k) r[k] = _mm256_add_epi16(r[k], _mm256_loadu_si256(at(adds[a] + b + 16 * k)));
    }
    for (int a = 0; a < sub_count; ++a) {
      for (int k = 0; k < kRegs; ++k) r[k] = _mm256_sub_epi16(r[k], _mm256_loadu_si256(at(subs[a] + b + 16 * k)));
    }
    for (int k = 0; k < kRegs; ++k) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + b + 16 * k), r[k]);
  }
#elif defined(AURORA_NEON)
  constexpr int kRegs = 16;
  constexpr int kBlock = kRegs * 8;
  static_assert(kAccDim % kBlock == 0);
  for (int b = 0; b < kAccDim; b += kBlock) {
    int16x8_t r[kRegs];
    for (int k = 0; k < kRegs; ++k) r[k] = vld1q_s16(src + b + 8 * k);
    for (int a = 0; a < add_count; ++a) {
      for (int k = 0; k < kRegs; ++k) r[k] = vaddq_s16(r[k], vld1q_s16(adds[a] + b + 8 * k));
    }
    for (int a = 0; a < sub_count; ++a) {
      for (int k = 0; k < kRegs; ++k) r[k] = vsubq_s16(r[k], vld1q_s16(subs[a] + b + 8 * k));
    }
    for (int k = 0; k < kRegs; ++k) vst1q_s16(dst + b + 8 * k, r[k]);
  }
#else
  for (int i = 0; i < kAccDim; ++i) {
    std::uint16_t v = static_cast<std::uint16_t>(src[i]);
    for (int a = 0; a < add_count; ++a) v = static_cast<std::uint16_t>(v + adds[a][i]);
    for (int a = 0; a < sub_count; ++a) v = static_cast<std::uint16_t>(v - subs[a][i]);
    dst[i] = static_cast<std::int16_t>(v);
  }
#endif
}

// Builds a side's accumulator from the cached one for its king view, adding and
// removing only the pieces that differ, and leaves the result in the cache.
void refresh(const Position& position, NnueState& state, Accumulator& acc, int perspective) {
  std::unique_ptr<RefreshCache>& cache = state.cache_slot.cache;
  if (!cache || cache->network_id != g_network_id) {
    if (!cache) cache = std::make_unique<RefreshCache>();
    for (auto& side : cache->entries) {
      for (auto& entry : side) {
        entry.values = g_network->feature_bias;
        entry.pieces = {};
      }
    }
    cache->network_id = g_network_id;
  }
  const int view = acc.view[perspective];
  RefreshCache::Entry& entry = cache->entries[perspective][view];
  Side& values = entry.values;
  const std::int16_t* adds[32];
  const std::int16_t* subs[32];
  int add_count = 0;
  int sub_count = 0;
  for (int color = 0; color < 2; ++color) {
    for (int type = 0; type < 6; ++type) {
      const Bitboard now =
          position.pieces(static_cast<Color>(color), static_cast<PieceType>(type));
      Bitboard& before = entry.pieces[color * 6 + type];
      const Piece piece = make_piece(static_cast<Color>(color), static_cast<PieceType>(type));
      Bitboard added = now & ~before;
      Bitboard removed = before & ~now;
      while (added) {
        const Square square = static_cast<Square>(pop_lsb(added));
        adds[add_count++] = weights_for(perspective, view, piece, square).data();
        if (add_count == 32) {
          update(values.data(), values.data(), adds, add_count, subs, 0);
          add_count = 0;
        }
      }
      while (removed) {
        const Square square = static_cast<Square>(pop_lsb(removed));
        subs[sub_count++] = weights_for(perspective, view, piece, square).data();
        if (sub_count == 32) {
          update(values.data(), values.data(), adds, 0, subs, sub_count);
          sub_count = 0;
        }
      }
      before = now;
    }
  }
  if (add_count + sub_count > 0) {
    update(values.data(), values.data(), adds, add_count, subs, sub_count);
  }
  acc.values[perspective] = values;
  acc.computed[perspective] = true;
}

// to = from + delta, or from - delta when going back up the stack. Both entries
// must have the same king view for this perspective.
void apply(const Delta& delta, bool backwards, const Accumulator& from, Accumulator& to,
           int perspective) {
  const auto& added = backwards ? delta.removed : delta.added;
  const auto& removed = backwards ? delta.added : delta.removed;
  const int added_count = backwards ? delta.removed_count : delta.added_count;
  const int removed_count = backwards ? delta.added_count : delta.removed_count;
  const int view = to.view[perspective];

  const Side& source = from.values[perspective];
  Side& values = to.values[perspective];
  // Every move adds and removes at least one piece.
  const std::int16_t* plus[2] = {};
  const std::int16_t* minus[2] = {};
  for (int i = 0; i < added_count; ++i) {
    plus[i] = weights_for(perspective, view, added[i].piece, added[i].square).data();
  }
  for (int i = 0; i < removed_count; ++i) {
    minus[i] = weights_for(perspective, view, removed[i].piece, removed[i].square).data();
  }
  update(source.data(), values.data(), plus, added_count, minus, removed_count);
  to.computed[perspective] = true;
}

// Starts the stack with the position before the first move, or the current one.
void start(NnueState& state, int white_view, int black_view) {
  if (state.stack.empty()) {
    state.stack.emplace_back();
  }
  state.stack[0].forget();
  state.stack[0].view = {static_cast<std::uint8_t>(white_view),
                         static_cast<std::uint8_t>(black_view)};
  state.size = 1;
}

const Accumulator& current_accumulator(const Position& position, NnueState& state) {
  if (state.network_id != g_network_id) {
    for (Accumulator& acc : state.stack) {
      acc.forget();
    }
    state.network_id = g_network_id;
  }
  if (state.size == 0) {
    start(state, view_of(position, 0), view_of(position, 1));
  }

  const std::size_t last = state.size - 1;
  auto& stack = state.stack;
  for (int p = 0; p < 2; ++p) {
    // Look back for a computed entry that the same king view connects to this one.
    std::size_t known = last;
    while (known > 0 && !stack[known].computed[p] && stack[known - 1].view[p] == stack[last].view[p]) {
      --known;
    }
    if (stack[known].computed[p]) {
      for (; known < last; ++known) {
        apply(stack[known + 1].delta, false, stack[known], stack[known + 1], p);
      }
    } else {
      // Start here and fill in the positions before it too, back to the last king
      // view change, so that their other continuations need not start over.
      refresh(position, state, stack[last], p);
      for (std::size_t i = last; i > 0 && stack[i - 1].view[p] == stack[i].view[p] &&
                                 !stack[i - 1].computed[p];
           --i) {
        apply(stack[i].delta, true, stack[i], stack[i - 1], p);
      }
    }
  }
  return stack[last];
}

#if AURORA_NNUE_THREAT_DIM > 0
// As update(), for the narrower int8 rows of the threats. src null means zeros.
void updateThreats(const std::int16_t* src, std::int16_t* dst, const std::int8_t* const* adds,
                   int add_count, const std::int8_t* const* subs, int sub_count) {
#if defined(__AVX2__)
  constexpr int kRegs = 8;
  constexpr int kBlock = kRegs * 16;
  const auto wide = [](const std::int8_t* p) {
    return _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
  };
  for (int b = 0; b < kThreatDim; b += kBlock) {
    __m256i r[kRegs];
    for (int k = 0; k < kRegs; ++k) {
      r[k] = src ? _mm256_load_si256(reinterpret_cast<const __m256i*>(src + b + 16 * k)) : _mm256_setzero_si256();
    }
    for (int a = 0; a < add_count; ++a) {
      for (int k = 0; k < kRegs; ++k) r[k] = _mm256_add_epi16(r[k], wide(adds[a] + b + 16 * k));
    }
    for (int a = 0; a < sub_count; ++a) {
      for (int k = 0; k < kRegs; ++k) r[k] = _mm256_sub_epi16(r[k], wide(subs[a] + b + 16 * k));
    }
    for (int k = 0; k < kRegs; ++k) _mm256_store_si256(reinterpret_cast<__m256i*>(dst + b + 16 * k), r[k]);
  }
#elif defined(AURORA_NEON)
  constexpr int kRegs = 16;  // In pairs: a row of 16 bytes widens to two.
  constexpr int kBlock = kRegs * 8;
  static_assert(kThreatDim % kBlock == 0);
  for (int b = 0; b < kThreatDim; b += kBlock) {
    int16x8_t r[kRegs];
    for (int k = 0; k < kRegs; ++k) r[k] = src ? vld1q_s16(src + b + 8 * k) : vdupq_n_s16(0);
    for (int a = 0; a < add_count; ++a) {
      for (int k = 0; k < kRegs; k += 2) {
        const int8x16_t row = vld1q_s8(adds[a] + b + 8 * k);
        r[k] = vaddw_s8(r[k], vget_low_s8(row));
        r[k + 1] = vaddw_high_s8(r[k + 1], row);
      }
    }
    for (int a = 0; a < sub_count; ++a) {
      for (int k = 0; k < kRegs; k += 2) {
        const int8x16_t row = vld1q_s8(subs[a] + b + 8 * k);
        r[k] = vsubw_s8(r[k], vget_low_s8(row));
        r[k + 1] = vsubw_high_s8(r[k + 1], row);
      }
    }
    for (int k = 0; k < kRegs; ++k) vst1q_s16(dst + b + 8 * k, r[k]);
  }
#else
  for (int i = 0; i < kThreatDim; ++i) {
    int v = src ? src[i] : 0;
    for (int a = 0; a < add_count; ++a) v += adds[a][i];
    for (int a = 0; a < sub_count; ++a) v -= subs[a][i];
    dst[i] = static_cast<std::int16_t>(v);
  }
#endif
}

// A stored board as bitboards, and the squares on which two boards differ.
ThreatBoard threatBoard(const std::array<std::uint8_t, 64>& board) {
  const auto where = [&](auto... pieces) {
#if defined(__AVX2__)
    const __m256i low = _mm256_load_si256(reinterpret_cast<const __m256i*>(board.data()));
    const __m256i high = _mm256_load_si256(reinterpret_cast<const __m256i*>(board.data() + 32));
    __m256i a = _mm256_setzero_si256(), b = _mm256_setzero_si256();
    ((a = _mm256_or_si256(a, _mm256_cmpeq_epi8(low, _mm256_set1_epi8(static_cast<char>(pieces)))),
      b = _mm256_or_si256(b, _mm256_cmpeq_epi8(high, _mm256_set1_epi8(static_cast<char>(pieces))))), ...);
    return static_cast<Bitboard>(static_cast<std::uint32_t>(_mm256_movemask_epi8(a))) |
           static_cast<Bitboard>(static_cast<std::uint32_t>(_mm256_movemask_epi8(b))) << 32;
#elif defined(AURORA_NEON)
    uint8x16_t found[4];
    for (int k = 0; k < 4; ++k) {
      const uint8x16_t part = vld1q_u8(board.data() + 16 * k);
      found[k] = vdupq_n_u8(0);
      ((found[k] = vorrq_u8(found[k], vceqq_u8(part, vdupq_n_u8(static_cast<std::uint8_t>(pieces))))), ...);
    }
    return moveMask(found[0], found[1], found[2], found[3]);
#else
    Bitboard found = 0;
    for (int s = 0; s < 64; ++s) found |= static_cast<Bitboard>(((board[static_cast<std::size_t>(s)] == pieces) || ...)) << s;
    return found;
#endif
  };
  const Bitboard occ = ~where(static_cast<int>(Piece::None));
  const Bitboard no_king = occ & ~where(5, 11);
  return {board.data(), occ, no_king, no_king & ~where(4, 10), where(1, 3, 7, 9)};
}

Bitboard differences(const std::array<std::uint8_t, 64>& a, const std::array<std::uint8_t, 64>& b) {
#if defined(__AVX2__)
  const auto half = [&](int at) {
    return static_cast<std::uint32_t>(_mm256_movemask_epi8(
        _mm256_cmpeq_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(a.data() + at)),
                          _mm256_load_si256(reinterpret_cast<const __m256i*>(b.data() + at)))));
  };
  return ~(static_cast<Bitboard>(half(32)) << 32 | half(0));
#elif defined(AURORA_NEON)
  const auto same = [&](int at) { return vceqq_u8(vld1q_u8(a.data() + at), vld1q_u8(b.data() + at)); };
  return ~moveMask(same(0), same(16), same(32), same(48));
#else
  Bitboard found = 0;
  for (std::size_t s = 0; s < 64; ++s) found |= static_cast<Bitboard>(a[s] != b[s]) << s;
  return found;
#endif
}

// Brings the threat sums of the last entry up to date, from the most similar of the boards
// at hand that this side sees the same way round: the nearest earlier entry that has its
// sums and the positions evaluated last. From nothing if none is similar.
void computeThreats(const Position& position, NnueState& state) {
  constexpr std::size_t kLookBack = 12;
  constexpr int kMostChanged = 8;  // Squares; with more, start from nothing.
  auto& stack = state.stack;
  const std::size_t last = state.size - 1;
  Accumulator& acc = stack[last];
  if (acc.threats_computed[0] && acc.threats_computed[1]) return;
  static_assert(sizeof(Piece) == 1);
  std::memcpy(acc.board.data(), position.board(), 64);

  auto& cache = state.cache_slot.threats;
  if (!cache) cache = std::make_unique<ThreatCache>();
  if (cache->network_id != g_network_id) {
    cache->network_id = g_network_id;
    for (auto& side : cache->recent) {
      for (auto& way : side) {
        for (auto& entry : way.entries) {  // The empty board has no threats.
          entry.values.fill(0);
          entry.board.fill(static_cast<std::uint8_t>(Piece::None));
        }
      }
    }
  }

  const PieceKinds kinds(position);
  const Bitboard now_no_king = position.occ_all() & ~(position.pieces(Color::White, PieceType::King) |
                                                      position.pieces(Color::Black, PieceType::King));
  const ThreatBoard now{acc.board.data(), position.occ_all(), now_no_king, now_no_king & ~kinds.queens,
                        kinds.knights | kinds.rooks};
  std::uint32_t added[256], removed[256];
  int added_count = 0, removed_count = 0;
  bool listed = false;
  Bitboard listed_changed = 0;  // What `added` and `removed` are against.
  const std::array<std::uint8_t, 64>* listed_board = nullptr;
  const std::int8_t* plus[2][256];
  const std::int8_t* minus[2][256];
  int plus_count[2] = {0, 0}, minus_count[2] = {0, 0};
  const std::int16_t* source[2] = {nullptr, nullptr};
  for (int p = 0; p < 2; ++p) {
    if (acc.threats_computed[p]) continue;
    const int way = acc.view[p] & 1;
    const std::array<std::uint8_t, 64>* board = nullptr;
    const std::int16_t* values = nullptr;
    Bitboard changed = 0;
    int fewest = kMostChanged + 1;
    const auto consider = [&](const std::array<std::uint8_t, 64>& other, const std::int16_t* sums) {
      const Bitboard different = differences(other, acc.board);
      if (const int count = popcount(different); count < fewest) {
        fewest = count;
        changed = different;
        board = &other;
        values = sums;
      }
    };
    for (std::size_t i = last; i-- > 0 && last - i <= kLookBack;) {
      if (stack[i].threats_computed[p] && (stack[i].view[p] & 1) == way) {
        consider(stack[i].board, stack[i].threat_values[p].data());
        break;
      }
    }
    for (const auto& entry : cache->recent[p][way].entries) consider(entry.board, entry.values.data());

    // Both sides often start from one board, though not from one copy of it.
    const bool same = listed && (board ? listed_board && listed_changed == changed && differences(*listed_board, *board) == 0
                                       : !listed_board);
    if (!same) {
      added_count = removed_count = 0;
      if (board) {
        compareThreats(threatBoard(*board), now, kinds, changed, added, added_count, removed, removed_count);
      } else {
        added_count = listThreats(now, added);
      }
      listed = true;
      listed_changed = changed;
      listed_board = board;
    }
    source[p] = values;
    const int flip = (p == 1 ? 56 : 0) ^ (way != 0 ? 7 : 0);
    const auto collect = [&](const std::uint32_t* keys, int count, const std::int8_t** rows, int& n) {
      for (int k = 0; k < count; ++k) {
        const int index = kThreatLookup(keys[k], p, flip);
        if (index < 0) continue;
        const std::int8_t* row = g_network->threat_weights[static_cast<std::size_t>(index)].data();
#if defined(__GNUC__) || defined(__clang__)
        for (int at = 0; at < kThreatDim; at += 64) __builtin_prefetch(row + at, 0, 3);
#endif
        rows[n++] = row;
      }
    };
    collect(added, added_count, plus[p], plus_count[p]);
    collect(removed, removed_count, minus[p], minus_count[p]);
  }
  for (int p = 0; p < 2; ++p) {
    if (acc.threats_computed[p]) continue;
    updateThreats(source[p], acc.threat_values[p].data(), plus[p], plus_count[p], minus[p], minus_count[p]);
    acc.threats_computed[p] = true;
    auto& recent = cache->recent[p][acc.view[p] & 1];
    auto& entry = recent.entries[recent.next];
    recent.next = (recent.next + 1) % ThreatCache::kRecent;
    entry.values = acc.threat_values[p];
    entry.board = acc.board;
  }
}

// out = the pieces' and the threats' sums, for the units of one half the threats reach.
void combine(const std::int16_t* pieces, const std::int16_t* threats, std::int16_t* out) {
#if defined(__AVX2__)
  for (int k = 0; k < kThreatDim / 2; k += 16) {
    _mm256_store_si256(reinterpret_cast<__m256i*>(out + k),
                       _mm256_adds_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(pieces + k)),
                                         _mm256_load_si256(reinterpret_cast<const __m256i*>(threats + k))));
  }
#elif defined(AURORA_NEON)
  for (int k = 0; k < kThreatDim / 2; k += 8) vst1q_s16(out + k, vqaddq_s16(vld1q_s16(pieces + k), vld1q_s16(threats + k)));
#else
  for (int k = 0; k < kThreatDim / 2; ++k) out[k] = static_cast<std::int16_t>(std::clamp(pieces[k] + threats[k], -32768, 32767));
#endif
}
#endif

// Bit k is set when first[k] and second[k] are both positive, for 64 values of each.
std::uint64_t bothPositive(const std::int16_t* first, const std::int16_t* second) {
#if defined(__AVX2__)
  const auto smaller = [&](int k) {
    return _mm256_min_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(first + k)),
                            _mm256_load_si256(reinterpret_cast<const __m256i*>(second + k)));
  };
  const auto half = [&](int k) {
    // Packing to bytes saturates, so it keeps the sign, and interleaves the two halves
    // by 128-bit lane; put them back.
    const __m256i bytes =
        _mm256_permute4x64_epi64(_mm256_packs_epi16(smaller(k), smaller(k + 16)), 0xd8);
    return static_cast<std::uint32_t>(
        _mm256_movemask_epi8(_mm256_cmpgt_epi8(bytes, _mm256_setzero_si256())));
  };
  return static_cast<std::uint64_t>(half(32)) << 32 | half(0);
#elif defined(AURORA_NEON)
  const auto part = [&](int k) {
    const auto positive = [&](int at) {
      return vmovn_u16(vcgtzq_s16(vminq_s16(vld1q_s16(first + at), vld1q_s16(second + at))));
    };
    return vcombine_u8(positive(k), positive(k + 8));
  };
  return moveMask(part(0), part(16), part(32), part(48));
#else
  std::uint64_t mask = 0;
  for (int k = 0; k < 64; ++k) {
    mask |= static_cast<std::uint64_t>(first[k] > 0 && second[k] > 0) << k;
  }
  return mask;
#endif
}

// For each byte, the positions of its set bits, padded to 8.
struct BitPositions {
  alignas(16) std::array<std::array<std::uint16_t, 8>, 256> of{};
  constexpr BitPositions() {
    for (int byte = 0; byte < 256; ++byte) {
      int n = 0;
      for (int bit = 0; bit < 8; ++bit) {
        if (byte & (1 << bit)) of[byte][n++] = static_cast<std::uint16_t>(bit);
      }
    }
  }
};
constexpr BitPositions kBitPositions;

constexpr int kHalf = kAccDim / 2;

// Lists the activations of a side that are not zero, those where values[i] and
// values[i + kHalf] are both positive: usually only a few percent. Each byte of the
// mask writes 8 slots and the list grows by its number of bits, which needs no
// branch per value; `inputs` needs 8 spare slots at the end. Returns the length.
int listActive(const std::int16_t* first, const std::int16_t* second, int units, std::uint16_t* inputs) {
  int count = 0;
  for (int block = 0; block < units; block += 64) {
    const std::uint64_t mask = bothPositive(first + block, second + block);
    for (std::uint64_t rest = mask; rest; rest &= ~(std::uint64_t{0xff} << (std::countr_zero(rest) & ~7))) {
      const int byte = std::countr_zero(rest) >> 3;
      const unsigned bits = static_cast<unsigned>(mask >> (8 * byte)) & 0xff;
      const std::uint16_t base = static_cast<std::uint16_t>(block + 8 * byte);
#if defined(__SSE2__)
      const __m128i positions =
          _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(kBitPositions.of[bits].data())),
                        _mm_set1_epi16(static_cast<short>(base)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(inputs + count), positions);
#else
      for (int k = 0; k < 8; ++k) inputs[count + k] = static_cast<std::uint16_t>(base + kBitPositions.of[bits][k]);
#endif
      count += std::popcount(bits);
    }
  }
  return count;
}

// Adds each listed activation, clamp(values[i] / kQA, 0, 1) times the same for
// values[i + kHalf], times its hidden weights to `z`.
void addActive(const std::uint16_t* inputs, int count, const std::int16_t* first, const std::int16_t* second,
               const UnitWeights* weights, Units& z) {
  static_assert(kHidden == 16);
  constexpr float kScale = 1.0f / (static_cast<float>(kQA) * kQA * kQH);
  const auto activation = [&](int i) {
    const int product = std::min<int>(first[i], kQA) * std::min<int>(second[i], kQA);
    return static_cast<float>(product) * kScale;
  };
#if defined(__AVX2__)
  // Two inputs at a time in integers: each activation becomes a 16-bit value
  // (the product of two clamped values, rounded to 1/32), so one madd multiplies
  // a pair of inputs by their weights for 8 units at once. Exact apart from the
  // rounding of each activation to half a unit of kQA * kQA (thousandths of a cp).
  // The int32 sums go to float every flush_inputs inputs, which the loader sets
  // from the network's largest hidden weight so that they cannot overflow.
  (void)activation;
  constexpr int kShift = 1;
  static_assert(((kQA * kQA + 1) >> kShift) <= 32767);
  const int flush = g_network->flush_inputs;
  constexpr float kIntScale = static_cast<float>(1 << kShift) * kScale;
  const auto act = [&](int i) {
    const int product = std::min<int>(first[i], kQA) * std::min<int>(second[i], kQA);
    return (product + (1 << (kShift - 1))) >> kShift;
  };
  const auto row = [&](int i) {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(weights[i].data()));
  };
  __m256 total[2] = {_mm256_loadu_ps(z.data()), _mm256_loadu_ps(z.data() + 8)};
  const __m256 scale = _mm256_set1_ps(kIntScale);
  int k = 0;
  while (k < count) {
    // Units 0-3 and 8-11 in `lo`, 4-7 and 12-15 in `hi` (unpack works per 128-bit lane).
    __m256i lo = _mm256_setzero_si256();
    __m256i hi = _mm256_setzero_si256();
    const int end = std::min(count, k + flush);
    for (; k + 1 < end; k += 2) {
      const int a0 = act(inputs[k]);
      const int a1 = act(inputs[k + 1]);
      const __m256i pair = _mm256_set1_epi32(static_cast<int>((static_cast<unsigned>(a1) << 16) | static_cast<unsigned>(a0)));
      const __m256i w0 = row(inputs[k]);
      const __m256i w1 = row(inputs[k + 1]);
      lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(w0, w1), pair));
      hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(w0, w1), pair));
    }
    if (k < end) {  // An odd one left: pair it with a zero activation.
      const __m256i pair = _mm256_set1_epi32(act(inputs[k]));
      const __m256i w0 = row(inputs[k]);
      lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(w0, w0), pair));
      hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(w0, w0), pair));
      ++k;
    }
    const __m256i first = _mm256_permute2x128_si256(lo, hi, 0x20);   // units 0-7
    const __m256i second = _mm256_permute2x128_si256(lo, hi, 0x31);  // units 8-15
    total[0] = _mm256_add_ps(total[0], _mm256_mul_ps(_mm256_cvtepi32_ps(first), scale));
    total[1] = _mm256_add_ps(total[1], _mm256_mul_ps(_mm256_cvtepi32_ps(second), scale));
  }
  _mm256_storeu_ps(z.data(), total[0]);
  _mm256_storeu_ps(z.data() + 8, total[1]);
#elif defined(__AVX2__) && defined(__FMA__)
  const auto low = [](__m256i w) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(w)));
  };
  const auto high = [](__m256i w) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(w, 1)));
  };
  __m256 sum[2] = {_mm256_loadu_ps(z.data()), _mm256_loadu_ps(z.data() + 8)};
  for (int k = 0; k < count; ++k) {
    const __m256 a = _mm256_set1_ps(activation(inputs[k]));
    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(weights[inputs[k]].data()));
    sum[0] = _mm256_fmadd_ps(a, low(w), sum[0]);
    sum[1] = _mm256_fmadd_ps(a, high(w), sum[1]);
  }
  _mm256_storeu_ps(z.data(), sum[0]);
  _mm256_storeu_ps(z.data() + 8, sum[1]);
#elif defined(AURORA_NEON)
  // As with AVX2: activations rounded to 16 bits, int32 sums.
  (void)activation;
  const int flush = g_network->flush_inputs;
  int k = 0;
  while (k < count) {
    int32x4_t sum[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
    for (const int end = std::min(count, k + flush); k < end; ++k) {
      const int i = inputs[k];
      const int product = std::min<int>(first[i], kQA) * std::min<int>(second[i], kQA);
      const std::int16_t a = static_cast<std::int16_t>((product + 1) >> 1);
      const int16x8_t low = vld1q_s16(weights[i].data());
      const int16x8_t high = vld1q_s16(weights[i].data() + 8);
      sum[0] = vmlal_n_s16(sum[0], vget_low_s16(low), a);
      sum[1] = vmlal_high_n_s16(sum[1], low, a);
      sum[2] = vmlal_n_s16(sum[2], vget_low_s16(high), a);
      sum[3] = vmlal_high_n_s16(sum[3], high, a);
    }
    for (int j = 0; j < 4; ++j) {
      vst1q_f32(z.data() + 4 * j, vfmaq_n_f32(vld1q_f32(z.data() + 4 * j), vcvtq_f32_s32(sum[j]), 2.0f * kScale));
    }
  }
#else
  for (int k = 0; k < count; ++k) {
    const float a = activation(inputs[k]);
    const UnitWeights& w = weights[inputs[k]];
    for (int j = 0; j < kHidden; ++j) z[j] += a * static_cast<float>(w[j]);
  }
#endif
}

#if defined(AURORA_ADD_PAIRS)
// As listActive() and addActive() for `units` inputs, whose sums are pieces + threats (or
// pieces alone, if threats is null), but with every activation worked out, 16 at a time, and
// the inputs taken in pairs. Returns false, having done nothing, if so many are active that
// the other way would have rounded in between.
bool addPairs(const std::int16_t* first, const std::int16_t* second, const std::int16_t* threats_first,
              const std::int16_t* threats_second, int units,
              const std::array<std::int16_t, 2 * kHidden>* weights, Units& z) {
  static_assert(kHidden == 16 && ((kQA * kQA + 1) >> 1) <= 32767);
  alignas(64) std::array<std::int16_t, kHalf> active;
  std::uint16_t pairs[kHalf / 2 + 8];
  int count = 0;
#if defined(__AVX2__)
  const __m256i zero = _mm256_setzero_si256();
  const __m256i top = _mm256_set1_epi16(kQA);
  const auto at = [](const std::int16_t* p) { return _mm256_load_si256(reinterpret_cast<const __m256i*>(p)); };
#else
  const int16x8_t zero = vdupq_n_s16(0);
  const int16x8_t top = vdupq_n_s16(kQA);
#endif
  for (int k = 0; k < units; k += 64) {
    std::uint32_t mask = 0;
#if defined(__AVX2__)
    for (int part = 0; part < 4; ++part) {
      const int i = k + 16 * part;
      __m256i x = at(first + i), y = at(second + i);
      if (threats_first) {
        x = _mm256_adds_epi16(x, at(threats_first + i));
        y = _mm256_adds_epi16(y, at(threats_second + i));
      }
      x = _mm256_min_epi16(_mm256_max_epi16(x, zero), top);
      y = _mm256_min_epi16(_mm256_max_epi16(y, zero), top);
      const __m256i a = _mm256_avg_epu16(_mm256_mullo_epi16(x, y), zero);  // (x * y + 1) >> 1
      _mm256_store_si256(reinterpret_cast<__m256i*>(active.data() + i), a);
      const int none = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, zero)));
      mask |= static_cast<std::uint32_t>(~none & 0xff) << (8 * part);
    }
#else
    uint16x8_t some[4];  // All ones for each pair with an activation that is not zero.
    for (int part = 0; part < 4; ++part) {
      uint32x4_t used[2];
      for (int h = 0; h < 2; ++h) {
        const int i = k + 16 * part + 8 * h;
        int16x8_t x = vld1q_s16(first + i), y = vld1q_s16(second + i);
        if (threats_first) {
          x = vqaddq_s16(x, vld1q_s16(threats_first + i));
          y = vqaddq_s16(y, vld1q_s16(threats_second + i));
        }
        x = vminq_s16(vmaxq_s16(x, zero), top);
        y = vminq_s16(vmaxq_s16(y, zero), top);
        const uint16x8_t a = vrshrq_n_u16(vreinterpretq_u16_s16(vmulq_s16(x, y)), 1);  // (x * y + 1) >> 1
        vst1q_s16(active.data() + i, vreinterpretq_s16_u16(a));
        used[h] = vtstq_u32(vreinterpretq_u32_u16(a), vreinterpretq_u32_u16(a));
      }
      some[part] = vcombine_u16(vmovn_u32(used[0]), vmovn_u32(used[1]));
    }
    const uint8x16_t none = vdupq_n_u8(0);
    mask = static_cast<std::uint32_t>(moveMask(vcombine_u8(vmovn_u16(some[0]), vmovn_u16(some[1])),
                                               vcombine_u8(vmovn_u16(some[2]), vmovn_u16(some[3])), none, none));
#endif
    // Usually only a few, so write four at once and go round again only for more.
    const std::uint16_t base = static_cast<std::uint16_t>(k / 2);
    const int found = std::popcount(mask);
    for (int n = 0; n < found; n += 4) {
      for (int m = 0; m < 4; ++m) {
        pairs[count + n + m] = static_cast<std::uint16_t>(base + std::countr_zero(mask));
        mask &= mask - 1;
      }
    }
    count += found;
  }
  if (count > g_network->safe_pairs) return false;
  if (count == 0) return true;
#if defined(__AVX2__)
  __m256i low = zero, high = zero;
  for (int n = 0; n < count; ++n) {
    std::int32_t two;
    std::memcpy(&two, active.data() + 2 * pairs[n], sizeof(two));
    const __m256i pair = _mm256_set1_epi32(two);
    const std::int16_t* w = weights[pairs[n]].data();
    low = _mm256_add_epi32(low, _mm256_madd_epi16(pair, at(w)));
    high = _mm256_add_epi32(high, _mm256_madd_epi16(pair, at(w + 16)));
  }
  const __m256 scale = _mm256_set1_ps(2.0f * (1.0f / (static_cast<float>(kQA) * kQA * kQH)));
  _mm256_storeu_ps(z.data(), _mm256_add_ps(_mm256_loadu_ps(z.data()), _mm256_mul_ps(_mm256_cvtepi32_ps(low), scale)));
  _mm256_storeu_ps(z.data() + 8, _mm256_add_ps(_mm256_loadu_ps(z.data() + 8), _mm256_mul_ps(_mm256_cvtepi32_ps(high), scale)));
#else
  // The two products of each unit side by side; they are added up at the end.
  int32x4_t sum[8];
  for (int32x4_t& part : sum) part = vdupq_n_s32(0);
  for (int n = 0; n < count; ++n) {
    std::int32_t two;
    std::memcpy(&two, active.data() + 2 * pairs[n], sizeof(two));
    const int16x8_t pair = vreinterpretq_s16_s32(vdupq_n_s32(two));
    const std::int16_t* w = weights[pairs[n]].data();
    for (int j = 0; j < 4; ++j) {
      const int16x8_t row = vld1q_s16(w + 8 * j);
      sum[2 * j] = vmlal_s16(sum[2 * j], vget_low_s16(row), vget_low_s16(pair));
      sum[2 * j + 1] = vmlal_high_s16(sum[2 * j + 1], row, pair);
    }
  }
  constexpr float kScale = 2.0f * (1.0f / (static_cast<float>(kQA) * kQA * kQH));
  for (int j = 0; j < 4; ++j) {
    const float32x4_t units_sum = vcvtq_f32_s32(vpaddq_s32(sum[2 * j], sum[2 * j + 1]));
    vst1q_f32(z.data() + 4 * j, vfmaq_n_f32(vld1q_f32(z.data() + 4 * j), units_sum, kScale));
  }
#endif
  return true;
}
#endif

bool within(const std::int16_t* values, std::size_t count, int limit) {
  return std::all_of(values, values + count, [limit](int v) { return std::abs(v) <= limit; });
}

}  // namespace

namespace detail {
bool g_active = false;

// Generated from networks/aurora.nnue by cmake/embed.cmake.
extern const unsigned char* const kDefaultNetwork;
extern const std::size_t kDefaultNetworkSize;
}

bool loadDefault() {
  std::istringstream in(std::string(reinterpret_cast<const char*>(detail::kDefaultNetwork),
                                    detail::kDefaultNetworkSize));
  return load(in);
}

bool load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return in && load(in);
}

bool load(std::istream& in) {
  const NnueHeader expected;
  NnueHeader header;
  in.read(reinterpret_cast<char*>(&header), sizeof(header));
  // Version 9 is version 8 followed by int32 kThreatDim and the threat weights.
  const bool with_threats = kThreatDim > 0 && header.version == 9;
  if (with_threats) header.version = expected.version;
  if (!in || std::memcmp(&header, &expected, sizeof(header)) != 0) {
    return false;
  }

  // Read into a separate network and only swap it in once it is complete.
  LargePagePtr<Network> network(new (allocateLargePages(sizeof(Network))) Network());
  const auto read = [&in](void* data, std::size_t bytes) {
    in.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
  };
  read(network->feature_weights.data(), sizeof(network->feature_weights));
  read(network->feature_bias.data(), sizeof(network->feature_bias));
  constexpr long long kMaxActivation = (static_cast<long long>(kQA) * kQA + 1) >> 1;
  // Stored unit by unit as int16; turned around and into floats here.
  std::vector<std::int16_t> hidden(static_cast<std::size_t>(kOutputBuckets) * kHidden * kAccDim);
  read(hidden.data(), hidden.size() * sizeof(hidden[0]));
  read(network->hidden_bias.data(), sizeof(network->hidden_bias));
  std::vector<float> l2(static_cast<std::size_t>(kOutputBuckets) * kL2 * kL2Inputs);
  read(l2.data(), l2.size() * sizeof(float));
  for (int b = 0; b < kOutputBuckets; ++b) {
    for (int k = 0; k < kL2; ++k) {
      for (int i = 0; i < kL2Inputs; ++i) {
        network->l2_weights[b][i][k] = l2[(static_cast<std::size_t>(b) * kL2 + k) * kL2Inputs + i];
      }
    }
  }
  read(network->l2_bias.data(), sizeof(network->l2_bias));
  read(network->output_weights.data(), sizeof(network->output_weights));
  read(network->output_bias.data(), sizeof(network->output_bias));
  read(network->head.data(), sizeof(network->head));
#if AURORA_NNUE_THREAT_DIM > 0
  if (with_threats) {
    std::int32_t dim = 0;
    read(&dim, sizeof(dim));
    if (dim != kThreatDim) return false;
    read(network->threat_weights.data(), sizeof(network->threat_weights));
  } else {  // A network from before them: threats that change nothing.
    std::memset(network->threat_weights.data(), 0, sizeof(network->threat_weights));
  }
#endif
  if (!in || in.peek() != std::istream::traits_type::eof()) {
    return false;
  }

  if (std::any_of(network->head.begin(), network->head.end(),
                  [](std::uint8_t head) { return head >= kOutputBuckets; })) {
    return false;
  }
  // Refuse anything that could overflow the inference sums.
  if (!within(network->feature_weights[0].data(), kFeatureDim * kAccDim, kMaxFeatureWeight) ||
      !within(network->feature_bias.data(), kAccDim, kMaxFeatureWeight) ||
      !within(hidden.data(), hidden.size(), kMaxHiddenWeight)) {
    return false;
  }
  for (int b = 0; b < kOutputBuckets; ++b) {
    for (int j = 0; j < kHidden; ++j) {
      for (int i = 0; i < kAccDim; ++i) {
        network->hidden_pairs[b][i / 2][2 * j + i % 2] = network->hidden_weights[b][i][j] =
            hidden[(static_cast<std::size_t>(b) * kHidden + j) * kAccDim + i];
      }
    }
  }
  {
    long long largest = 1;
    for (const std::int16_t w : hidden) largest = std::max<long long>(largest, std::abs(static_cast<int>(w)));
    // Each pair adds at most 2 * kMaxActivation * largest to an int32 sum.
    const long long pairs = ((1LL << 31) - 1) / (2 * kMaxActivation * largest);
    network->flush_inputs = static_cast<int>(std::clamp<long long>(2 * pairs, 2, 1 << 20));
    // For each unit and each stretch of inputs addPairs() takes at once: as many pairs as fit
    // if the ones with the largest weights are all fully active.
    network->safe_pairs = kAccDim;
    constexpr int kReach = kThreatDim / 2;
    std::vector<long long> sums;
    for (std::size_t unit = 0; unit < hidden.size(); unit += kAccDim) {
      for (const auto& [from, to] : {std::pair{0, kReach}, {kReach, kHalf}, {kHalf, kHalf + kReach}, {kHalf + kReach, kAccDim}}) {
        sums.clear();
        for (int i = from; i < to; i += 2) {
          const std::int16_t* w = hidden.data() + unit + i;
          sums.push_back(std::abs(static_cast<int>(w[0])) + std::abs(static_cast<int>(w[1])));
        }
        std::sort(sums.begin(), sums.end(), std::greater<>());
        long long sum = 0;
        for (std::size_t n = 0; n < sums.size(); ++n) {
          sum += sums[n] * kMaxActivation;
          if (sum >= 1LL << 31) {
            network->safe_pairs = std::min(network->safe_pairs, static_cast<int>(n));
            break;
          }
        }
      }
    }
  }
  const auto finite = [](const auto& values) {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
  };
  if (!finite(l2)) return false;
  for (int b = 0; b < kOutputBuckets; ++b) {
    if (!finite(network->hidden_bias[b]) || !finite(network->l2_bias[b]) ||
        !finite(network->output_weights[b])) {
      return false;
    }
  }
  if (!finite(network->output_bias)) return false;

  g_network = std::move(network);
  ++g_network_id;
  detail::g_active = g_enabled;
  return true;
}

bool isLoaded() {
  return g_network != nullptr;
}

std::uint32_t networkId() {
  return g_network_id;
}

void setEnabled(bool enabled) {
  g_enabled = enabled;
  detail::g_active = g_enabled && isLoaded();
}

void reset(NnueState& state) {
  state.size = 0;
}

void push(NnueState& state, const Delta& delta, const Position& position) {
  const int white_view = view_of(position, 0);
  const int black_view = view_of(position, 1);
  if (state.size == 0) {
    // The position before this move, not evaluated yet. Only a king move changes
    // a king view, and then the delta says where that king came from.
    int before[2] = {white_view, black_view};
    for (int i = 0; i < delta.removed_count; ++i) {
      const Piece piece = delta.removed[i].piece;
      if (piece_type_of(piece) == PieceType::King) {
        const int color = static_cast<int>(color_of(piece));
        before[color] = kingView(color, square_index(delta.removed[i].square));
      }
    }
    start(state, before[0], before[1]);
  }
  if (state.size == state.stack.size()) {
    state.stack.emplace_back();
  }
  Accumulator& next = state.stack[state.size++];
  next.delta = delta;
  next.view = {static_cast<std::uint8_t>(white_view), static_cast<std::uint8_t>(black_view)};
  next.forget();
}

void pop(NnueState& state) {
  --state.size;
}

int evaluate(const Position& position) {
  const Accumulator& acc = current_accumulator(position, position.nnue_state());
#if AURORA_NNUE_THREAT_DIM > 0
  computeThreats(position, position.nnue_state());
#endif
  const int stm = static_cast<int>(position.side_to_move());
  const auto officers = [&](Color color) {
    return popcount(position.occ(color) & ~position.pieces(color, PieceType::Pawn) &
                    ~position.pieces(color, PieceType::King));
  };
  const Color us = position.side_to_move();
  const int kind = positionKind(
      popcount(position.occ_all()), position.pieces(us, PieceType::Queen) != 0,
      position.pieces(opposite(us), PieceType::Queen) != 0,
      pawnLayout(position.pieces(Color::White, PieceType::Pawn) |
                 position.pieces(Color::Black, PieceType::Pawn)),
      std::max(officers(Color::White), officers(Color::Black)) >= 2);
  const int bucket = g_network->head[kind];
  const auto& weights = g_network->hidden_weights[bucket];
  Units z = g_network->hidden_bias[bucket];
  alignas(64) std::array<std::uint16_t, kHalf + 8> inputs;
  for (int side = 0; side < 2; ++side) {
    const int view = side == 0 ? stm : stm ^ 1;
    const std::int16_t* pieces = acc.values[view].data();
    const UnitWeights* rows = weights.data() + side * kHalf;
#if AURORA_NNUE_THREAT_DIM > 0
    constexpr int kReach = kThreatDim / 2;
    const std::int16_t* threats = acc.threat_values[view].data();
#if defined(AURORA_ADD_PAIRS)
    const auto* pairs = g_network->hidden_pairs[bucket].data() + side * kHalf / 2;
    if (!addPairs(pieces, pieces + kHalf, threats, threats + kReach, kReach, pairs, z))
#endif
    {
      alignas(64) std::int16_t sums[2][kReach];
      for (int half = 0; half < 2; ++half) combine(pieces + half * kHalf, threats + half * kReach, sums[half]);
      addActive(inputs.data(), listActive(sums[0], sums[1], kReach, inputs.data()), sums[0], sums[1], rows, z);
    }
#else
    constexpr int kReach = 0;
#endif
    if constexpr (kReach < kHalf) {
      const std::int16_t* first = pieces + kReach;
      const std::int16_t* second = pieces + kHalf + kReach;
#if defined(AURORA_ADD_PAIRS)
      if (!addPairs(first, second, nullptr, nullptr, kHalf - kReach, pairs + kReach / 2, z))
#endif
        addActive(inputs.data(), listActive(first, second, kHalf - kReach, inputs.data()), first, second, rows + kReach, z);
    }
  }
  // As nnue::tail(), input by input.
  alignas(64) std::array<float, kL2> u = g_network->l2_bias[bucket];
  for (int j = 0; j < kHidden; ++j) {
    const float h = std::clamp(z[j], 0.0f, 1.0f);
    if (h == 0.0f) continue;
    const float h2 = h * h;
    const auto& plain = g_network->l2_weights[bucket][j];
    const auto& squared = g_network->l2_weights[bucket][kHidden + j];
    for (int k = 0; k < kL2; ++k) u[k] += h * plain[k] + h2 * squared[k];
  }
  float out = g_network->output_bias[bucket];
  for (int k = 0; k < kL2; ++k) out += std::clamp(u[k], 0.0f, 1.0f) * g_network->output_weights[bucket][k];
  const float score = std::clamp(out * kScoreScale, -static_cast<float>(kMaxScore),
                                 static_cast<float>(kMaxScore));
  const int clamped = static_cast<int>(std::lround(score));
  return stm == 0 ? clamped : -clamped;
}

}  // namespace aurora::nnue
