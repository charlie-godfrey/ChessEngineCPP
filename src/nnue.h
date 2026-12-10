#pragma once

#include "move.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace aurora {

class Position;

namespace nnue {

constexpr int kFeatureDim = 64 * 12 * 64;
constexpr int kAccDim = 256;
constexpr int kInputDim = 512;
constexpr int kH1Dim = 128;
constexpr int kH2Dim = 32;

struct Accumulator {
  std::array<std::int32_t, kAccDim> white{};
  std::array<std::int32_t, kAccDim> black{};
  bool white_valid = false;
  bool black_valid = false;
};

// One accumulator per move made, so undoing a move is just a pop. Stays empty
// while NNUE is off, which keeps Position cheap to copy.
struct NnueState {
  std::vector<Accumulator> stack;
  std::size_t size = 0;
  std::uint32_t network_id = 0;  // Network the accumulators were built from.
};

// The pieces a move takes off and puts on the board.
struct Delta {
  struct Change {
    Piece piece;
    Square square;
  };
  std::array<Change, 2> added;
  std::array<Change, 2> removed;
  int added_count = 0;
  int removed_count = 0;

  Delta() {}
  void add(Piece piece, Square square) { added[added_count++] = {piece, square}; }
  void remove(Piece piece, Square square) { removed[removed_count++] = {piece, square}; }
};

// Replaces the current network. On failure the previous one stays in use. Must
// not be called while a search is running.
bool load(const std::string& path);
bool isLoaded();
void setEnabled(bool enabled);

namespace detail {
extern bool g_active;  // enabled by the user and a network is loaded
}
inline bool enabled() { return detail::g_active; }

void reset(NnueState& state);
// Call after the board has been updated for the move.
void push(const Position& position, NnueState& state, const Delta& delta);
void pop(NnueState& state);

int evaluate(const Position& position);

void extractFeatures(const Position& position, Color perspective, std::vector<std::uint16_t>& out);

}  // namespace nnue
}  // namespace aurora
