#include "nnue.h"

#include "nnue_format.h"
#include "bitboard.h"
#include "position.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <utility>

namespace aurora::nnue {

namespace {

struct NnueWeights {
  NnueHeader header{};
  std::vector<std::int16_t> acc_bias;
  std::vector<std::int16_t> acc_weights;
  std::vector<std::int16_t> l1_bias;
  std::vector<std::int16_t> l1_weights;
  std::vector<std::int16_t> l2_bias;
  std::vector<std::int16_t> l2_weights;
  std::vector<std::int16_t> out_weights;
  std::int32_t out_bias = 0;
};

bool g_enabled = false;
NnueWeights g_weights{};
std::uint32_t g_network_id = 0;  // Bumped by every successful load; 0 = none.

int orient_square(Color perspective, int sq) {
  return perspective == Color::White ? sq : (sq ^ 56);
}

int piece_index(Color perspective, Piece piece) {
  const Color color = color_of(piece);
  const PieceType type = piece_type_of(piece);
  if (type == PieceType::None) {
    return -1;
  }
  const int base = (color == perspective) ? 0 : 6;
  return base + static_cast<int>(type);
}

int feature_index(Color perspective, Square king_sq, Square sq, Piece piece) {
  if (king_sq == Square::None) {
    return -1;
  }
  const int pi = piece_index(perspective, piece);
  if (pi < 0) {
    return -1;
  }
  const int k = orient_square(perspective, square_index(king_sq));
  const int s = orient_square(perspective, square_index(sq));
  return k * (12 * 64) + pi * 64 + s;
}

using AccumulatorSide = std::array<std::int32_t, kAccDim>;

const std::int16_t* feature_weights(int index) {
  return &g_weights.acc_weights[static_cast<std::size_t>(index) * kAccDim];
}

void refresh(const Position& position, Color perspective, AccumulatorSide& acc) {
  std::copy(g_weights.acc_bias.begin(), g_weights.acc_bias.end(), acc.begin());
  const Square king_sq = position.king_square(perspective);
  Bitboard occ = position.occ_all();
  while (occ) {
    const Square square = static_cast<Square>(pop_lsb(occ));
    const std::int16_t* weights =
        feature_weights(feature_index(perspective, king_sq, square, position.piece_on(square)));
    for (int i = 0; i < kAccDim; ++i) {
      acc[i] += weights[i];
    }
  }
}

void apply_delta(const Position& position, Color perspective, const Delta& delta,
                 const AccumulatorSide& from, AccumulatorSide& to) {
  const Square king_sq = position.king_square(perspective);
  to = from;
  for (int n = 0; n < delta.removed_count; ++n) {
    const auto& change = delta.removed[n];
    const std::int16_t* weights =
        feature_weights(feature_index(perspective, king_sq, change.square, change.piece));
    for (int i = 0; i < kAccDim; ++i) {
      to[i] -= weights[i];
    }
  }
  for (int n = 0; n < delta.added_count; ++n) {
    const auto& change = delta.added[n];
    const std::int16_t* weights =
        feature_weights(feature_index(perspective, king_sq, change.square, change.piece));
    for (int i = 0; i < kAccDim; ++i) {
      to[i] += weights[i];
    }
  }
}

const Accumulator& current_accumulator(const Position& position, NnueState& state) {
  if (state.network_id != g_network_id) {
    for (Accumulator& acc : state.stack) {
      acc.white_valid = acc.black_valid = false;
    }
    state.network_id = g_network_id;
  }
  if (state.size == 0) {
    state.size = 1;
    if (state.stack.empty()) {
      state.stack.emplace_back();
    }
    state.stack[0].white_valid = state.stack[0].black_valid = false;
  }
  Accumulator& acc = state.stack[state.size - 1];
  if (!acc.white_valid) {
    refresh(position, Color::White, acc.white);
    acc.white_valid = true;
  }
  if (!acc.black_valid) {
    refresh(position, Color::Black, acc.black);
    acc.black_valid = true;
  }
  return acc;
}

inline int clamp_activation(int v, int max_v) {
  if (v < 0) return 0;
  if (v > max_v) return max_v;
  return v;
}

int eval_network(const std::array<std::int32_t, kAccDim>& acc_a,
                 const std::array<std::int32_t, kAccDim>& acc_b,
                 int feature_count) {
  const int activation_max = g_weights.header.activation_max;
  const int in_scale = g_weights.header.in_scale;
  const int out_scale = g_weights.header.out_scale;

  // Scale and clamp the inputs once; every hidden neuron reads the same 512
  // values. 16-bit operands let the compiler vectorise the dot products.
  const int divisor = in_scale * feature_count;
  std::array<std::int16_t, kInputDim> input;
  for (int j = 0; j < kAccDim; ++j) {
    input[j] = static_cast<std::int16_t>(clamp_activation(acc_a[j] / divisor, activation_max));
    input[kAccDim + j] =
        static_cast<std::int16_t>(clamp_activation(acc_b[j] / divisor, activation_max));
  }

  std::array<int, kH1Dim> h1;
  for (int i = 0; i < kH1Dim; ++i) {
    const std::int16_t* weights = &g_weights.l1_weights[static_cast<std::size_t>(i) * kInputDim];
    int sum = 0;
    for (int j = 0; j < kInputDim; ++j) {
      sum += input[j] * weights[j];
    }
    h1[i] = clamp_activation(sum + g_weights.l1_bias[i], activation_max);
  }

  std::array<int, kH2Dim> h2{};
  for (int i = 0; i < kH2Dim; ++i) {
    int sum = g_weights.l2_bias[i];
    const std::size_t base = static_cast<std::size_t>(i) * kH1Dim;
    for (int j = 0; j < kH1Dim; ++j) {
      sum += h1[j] * g_weights.l2_weights[base + j];
    }
    h2[i] = clamp_activation(sum, activation_max);
  }

  std::int64_t out = g_weights.out_bias;
  for (int i = 0; i < kH2Dim; ++i) {
    out += static_cast<std::int64_t>(h2[i]) * g_weights.out_weights[i];
  }
  return static_cast<int>(out / out_scale);
}

}  // namespace

namespace detail {
bool g_active = false;
}

bool load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return false;
  }
  NnueHeader header{};
  in.read(reinterpret_cast<char*>(&header), sizeof(header));
  if (!in || std::memcmp(header.magic, "AURNNUE", 7) != 0) {
    return false;
  }
  if (header.version != 2 ||
      header.feature_dim != static_cast<std::uint32_t>(kFeatureDim) ||
      header.acc_dim != static_cast<std::uint32_t>(kAccDim) ||
      header.h1_dim != static_cast<std::uint32_t>(kH1Dim) ||
      header.h2_dim != static_cast<std::uint32_t>(kH2Dim)) {
    return false;
  }
  // Above kMaxActivation the first hidden layer's sum can overflow 32 bits.
  if (header.activation_max < 1 || header.activation_max > kMaxActivation ||
      header.in_scale < 1 || header.in_scale > 65536 || header.out_scale < 1) {
    return false;
  }

  // Read into a separate network and only swap it in once it is complete.
  NnueWeights loaded;
  loaded.header = header;
  const auto read_weights = [&in](std::vector<std::int16_t>& out, std::size_t count) {
    out.resize(count);
    in.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(count * sizeof(std::int16_t)));
  };
  read_weights(loaded.acc_bias, kAccDim);
  read_weights(loaded.acc_weights, static_cast<std::size_t>(kFeatureDim) * kAccDim);
  read_weights(loaded.l1_bias, kH1Dim);
  read_weights(loaded.l1_weights, static_cast<std::size_t>(kH1Dim) * kInputDim);
  read_weights(loaded.l2_bias, kH2Dim);
  read_weights(loaded.l2_weights, static_cast<std::size_t>(kH2Dim) * kH1Dim);
  read_weights(loaded.out_weights, kH2Dim);
  in.read(reinterpret_cast<char*>(&loaded.out_bias), sizeof(loaded.out_bias));
  if (!in) {
    return false;
  }

  g_weights = std::move(loaded);
  ++g_network_id;
  detail::g_active = g_enabled;
  return true;
}

bool isLoaded() {
  return g_network_id != 0;
}

void setEnabled(bool enabled) {
  g_enabled = enabled;
  detail::g_active = g_enabled && isLoaded();
}

void reset(NnueState& state) {
  state.size = 0;
}

void push(const Position& position, NnueState& state, const Delta& delta) {
  if (state.size == 0) {
    // Nothing known about the position before this move: leave a placeholder so
    // the matching pop lines up, and let both sides refresh when needed.
    state.size = 1;
    if (state.stack.empty()) {
      state.stack.emplace_back();
    }
    state.stack[0].white_valid = state.stack[0].black_valid = false;
  }
  if (state.size == state.stack.size()) {
    state.stack.emplace_back();
  }
  const Accumulator& previous = state.stack[state.size - 1];
  Accumulator& next = state.stack[state.size];
  ++state.size;

  // Features are relative to the perspective's own king, so a king move only
  // forces a refresh for the side whose king moved.
  const Piece moved = delta.added[0].piece;
  next.white_valid = previous.white_valid && moved != Piece::WhiteKing;
  next.black_valid = previous.black_valid && moved != Piece::BlackKing;
  if (next.white_valid) {
    apply_delta(position, Color::White, delta, previous.white, next.white);
  }
  if (next.black_valid) {
    apply_delta(position, Color::Black, delta, previous.black, next.black);
  }
}

void pop(NnueState& state) {
  --state.size;
}

int evaluate(const Position& position) {
  if (!enabled()) {
    return 0;
  }
  const Accumulator& acc = current_accumulator(position, position.nnue_state());
  const int feature_count = popcount(position.occ_all());
  const Color stm = position.side_to_move();
  const int raw = (stm == Color::White)
                    ? eval_network(acc.white, acc.black, feature_count)
                    : eval_network(acc.black, acc.white, feature_count);
  return stm == Color::White ? raw : -raw;
}

void extractFeatures(const Position& position, Color perspective, std::vector<std::uint16_t>& out) {
  out.clear();
  const Square king_sq = position.king_square(perspective);
  if (king_sq == Square::None) {
    return;
  }
  for (int color = 0; color < 2; ++color) {
    for (int type = 0; type < 6; ++type) {
      Bitboard bb = position.pieces(static_cast<Color>(color), static_cast<PieceType>(type));
      while (bb) {
        const int sq = pop_lsb(bb);
        const Square square = static_cast<Square>(sq);
        const Piece piece = make_piece(static_cast<Color>(color), static_cast<PieceType>(type));
        const int idx = feature_index(perspective, king_sq, square, piece);
        if (idx >= 0) {
          out.push_back(static_cast<std::uint16_t>(idx));
        }
      }
    }
  }
}

}  // namespace aurora::nnue
