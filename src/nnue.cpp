#include "nnue.h"

#include "bitboard.h"
#include "position.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <istream>
#include <memory>
#include <sstream>
#include <utility>

namespace aurora::nnue {

namespace {

using Side = std::array<std::int16_t, kAccDim>;

struct Network {
  alignas(64) std::array<Side, kFeatureDim> feature_weights;
  alignas(64) Side feature_bias;
  alignas(64) std::array<std::array<Side, 2>, kOutputBuckets> output_weights;  // [own, opponent]
  std::array<std::int32_t, kOutputBuckets> output_bias;
  std::array<std::uint8_t, kPositionKinds> head;  // Output head of each kind of position.
};

// Far beyond any real evaluation, and safely below the mate scores.
constexpr int kMaxScore = 20000;

bool g_enabled = false;
std::unique_ptr<const Network> g_network;
std::uint32_t g_network_id = 0;  // Bumped by every successful load; 0 = none.

const Side& weights_for(int perspective, int view, Piece piece, Square square) {
  return g_network->feature_weights[featureIndex(
      perspective, view, static_cast<int>(color_of(piece)), static_cast<int>(piece_type_of(piece)),
      square_index(square))];
}

int view_of(const Position& position, int perspective) {
  return kingView(perspective, square_index(position.king_square(static_cast<Color>(perspective))));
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
        const Side& weights = weights_for(perspective, view, piece, square);
        for (int i = 0; i < kAccDim; ++i) values[i] = static_cast<std::int16_t>(values[i] + weights[i]);
      }
      while (removed) {
        const Square square = static_cast<Square>(pop_lsb(removed));
        const Side& weights = weights_for(perspective, view, piece, square);
        for (int i = 0; i < kAccDim; ++i) values[i] = static_cast<std::int16_t>(values[i] - weights[i]);
      }
      before = now;
    }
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
  const Side& plus = weights_for(perspective, view, added[0].piece, added[0].square);
  const Side& minus = weights_for(perspective, view, removed[0].piece, removed[0].square);
  for (int i = 0; i < kAccDim; ++i) {
    values[i] = static_cast<std::int16_t>(source[i] + plus[i] - minus[i]);
  }
  if (added_count > 1) {
    const Side& weights = weights_for(perspective, view, added[1].piece, added[1].square);
    for (int i = 0; i < kAccDim; ++i) {
      values[i] = static_cast<std::int16_t>(values[i] + weights[i]);
    }
  }
  if (removed_count > 1) {
    const Side& weights = weights_for(perspective, view, removed[1].piece, removed[1].square);
    for (int i = 0; i < kAccDim; ++i) {
      values[i] = static_cast<std::int16_t>(values[i] - weights[i]);
    }
  }
  to.computed[perspective] = true;
}

// Starts the stack with the position before the first move, or the current one.
void start(NnueState& state, int white_view, int black_view) {
  if (state.stack.empty()) {
    state.stack.emplace_back();
  }
  state.stack[0].computed = {false, false};
  state.stack[0].view = {static_cast<std::uint8_t>(white_view),
                         static_cast<std::uint8_t>(black_view)};
  state.size = 1;
}

const Accumulator& current_accumulator(const Position& position, NnueState& state) {
  if (state.network_id != g_network_id) {
    for (Accumulator& acc : state.stack) {
      acc.computed = {false, false};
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

// Sum of weight * clamp(value, 0, kQA)^2. clamped * weight fits 16 bits, which lets
// the compiler use its fastest multiply-and-add instructions. Each block of 256
// fits 32 bits: 256 * 255 * (255 * 128) < 2^31.
std::int64_t activate(const Side& values, const Side& weights) {
  std::int64_t total = 0;
  for (int block = 0; block < kAccDim; block += 256) {
    std::int32_t sum = 0;
    for (int i = block; i < block + 256; ++i) {
      const std::int16_t clamped = std::clamp<std::int16_t>(values[i], 0, kQA);
      const std::int16_t product = static_cast<std::int16_t>(clamped * weights[i]);
      sum += product * clamped;
    }
    total += sum;
  }
  return total;
}

bool within(const std::int16_t* values, std::size_t count, int limit) {
  return std::all_of(values, values + count, [limit](int v) { return std::abs(v) <= limit; });
}

}  // namespace

namespace detail {
bool g_active = false;

// Generated from networks/aurora.nnue by cmake/embed.cmake.
extern const unsigned char kDefaultNetwork[];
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
  if (!in || std::memcmp(&header, &expected, sizeof(header)) != 0) {
    return false;
  }

  // Read into a separate network and only swap it in once it is complete.
  auto network = std::make_unique<Network>();
  const auto read = [&in](void* data, std::size_t bytes) {
    in.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
  };
  read(network->feature_weights.data(), sizeof(network->feature_weights));
  read(network->feature_bias.data(), sizeof(network->feature_bias));
  read(network->output_weights.data(), sizeof(network->output_weights));
  read(network->output_bias.data(), sizeof(network->output_bias));
  read(network->head.data(), sizeof(network->head));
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
      !within(network->output_weights[0][0].data(), kOutputBuckets * 2 * kAccDim,
              kMaxOutputWeight)) {
    return false;
  }

  g_network = std::move(network);
  ++g_network_id;
  detail::g_active = g_enabled;
  return true;
}

bool isLoaded() {
  return g_network != nullptr;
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
  next.computed = {false, false};
}

void pop(NnueState& state) {
  --state.size;
}

int evaluate(const Position& position) {
  const Accumulator& acc = current_accumulator(position, position.nnue_state());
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
  const auto& output = g_network->output_weights[bucket];
  const std::int64_t sum =
      activate(acc.values[stm], output[0]) + activate(acc.values[stm ^ 1], output[1]);
  const std::int64_t score =
      (sum / kQA + g_network->output_bias[bucket]) * kScoreScale / (kQA * kQB);
  const int clamped = static_cast<int>(std::clamp<std::int64_t>(score, -kMaxScore, kMaxScore));
  return stm == 0 ? clamped : -clamped;
}

}  // namespace aurora::nnue
