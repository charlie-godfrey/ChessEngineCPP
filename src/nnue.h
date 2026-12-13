#pragma once

#include "move.h"
#include "nnue_format.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace aurora {

class Position;

namespace nnue {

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

struct Accumulator {
  alignas(64) std::array<std::array<std::int16_t, kAccDim>, 2> values;  // [perspective]
  Delta delta;  // Change from the previous entry; unused in the first one.
  std::array<std::uint8_t, 2> view{};      // kingView() for each side
  std::array<bool, 2> computed{false, false};
};

// One accumulator per move made, so undoing a move is just a pop. Entries are only
// computed when a position is evaluated. Stays empty while NNUE is off, which
// keeps Position cheap to copy.
struct NnueState {
  std::vector<Accumulator> stack;
  std::size_t size = 0;
  std::uint32_t network_id = 0;  // Network the accumulators were built from.
};

// Replaces the current network. On failure the previous one stays in use. Must
// not be called while a search is running.
bool load(const std::string& path);
bool load(std::istream& in);
// The network built into the engine. NNUE still has to be enabled.
bool loadDefault();
bool isLoaded();
void setEnabled(bool enabled);

namespace detail {
extern bool g_active;  // enabled by the user and a network is loaded
}
inline bool enabled() { return detail::g_active; }

void reset(NnueState& state);
// `position` is the one after the move.
void push(NnueState& state, const Delta& delta, const Position& position);
void pop(NnueState& state);

// Score from White's point of view. Requires enabled().
int evaluate(const Position& position);

}  // namespace nnue
}  // namespace aurora
