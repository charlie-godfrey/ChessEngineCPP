#pragma once

#include "move.h"
#include "nnue_format.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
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
#if AURORA_NNUE_THREAT_DIM > 0
  // The sums of the threat inputs for each side, filled in only for positions that are
  // evaluated, and the board they stand for. See threats.h.
  alignas(64) std::array<std::array<std::int16_t, kThreatDim>, 2> threat_values;
  alignas(64) std::array<std::uint8_t, 64> board;  // The Piece on each square; set with the sums.
  std::array<bool, 2> threats_computed{false, false};
#endif
  void forget() {
    computed = {false, false};
#if AURORA_NNUE_THREAT_DIM > 0
    threats_computed = {false, false};
#endif
  }
};

// One accumulator per move made, so undoing a move is just a pop. Entries are only
// computed when a position is evaluated. Stays empty while NNUE is off, which
// keeps Position cheap to copy.
// The last accumulator built for each side and king view, with the board it was
// built from. Rebuilding for that view then only has to apply the differences.
struct RefreshCache {
  struct Entry {
    alignas(64) std::array<std::int16_t, kAccDim> values;
    std::array<std::uint64_t, 12> pieces{};  // [color * 6 + type]
  };
  std::array<std::array<Entry, kKingViews>, 2> entries;  // [perspective][view]
  std::uint32_t network_id = 0;
};

#if AURORA_NNUE_THREAT_DIM > 0
// The last positions whose threats were summed, for each side and each way round it sees
// the board: a search often evaluates several continuations of one position in a row.
struct ThreatCache {
  static constexpr std::size_t kRecent = 4;
  struct Entry {
    alignas(64) std::array<std::int16_t, kThreatDim> values;
    alignas(64) std::array<std::uint8_t, 64> board;
  };
  struct Recent {
    std::array<Entry, kRecent> entries;
    std::size_t next = 0;
  };
  std::array<std::array<Recent, 2>, 2> recent;  // [perspective][king on e-h]
  std::uint32_t network_id = 0;
};
#endif

// Each entry records the board it stands for, so a cache is right for any position.
// Copies start without one rather than share it, as copies may go to other threads.
class CacheSlot {
 public:
  CacheSlot() = default;
  CacheSlot(const CacheSlot&) {}
  CacheSlot& operator=(const CacheSlot&) { return *this; }
  CacheSlot(CacheSlot&&) noexcept = default;
  CacheSlot& operator=(CacheSlot&&) noexcept = default;
  std::unique_ptr<RefreshCache> cache;  // Made on first use.
#if AURORA_NNUE_THREAT_DIM > 0
  std::unique_ptr<ThreatCache> threats;
#endif
};

struct NnueState {
  std::vector<Accumulator> stack;
  CacheSlot cache_slot;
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
// Different after every successful load.
std::uint32_t networkId();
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
