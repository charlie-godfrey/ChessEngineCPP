#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace aurora {

// How long to think. There are two parts: how much of the clock a normal move
// deserves, set before the search, and how hard this particular move looks,
// judged after every iteration.

struct TimeBudget {
  int soft_ms = 0;  // For a normal move; scaled by MoveDifficulty.
  int hard_ms = 0;  // Never think longer than this.
};

// Splits the clock over the moves still expected. moves_to_go is 0 when the time
// is for the rest of the game.
inline TimeBudget allocateTime(int time_left, int increment, int moves_to_go, int overhead,
                               int move_number) {
  const double left = std::max(1, time_left - overhead);
  const bool rest_of_game = moves_to_go <= 0;
  const int horizon = rest_of_game ? 50 : std::min(moves_to_go, 50);
  // Every later move also brings an increment and loses some time to the GUI,
  // though usually less than the overhead allows for. Counting only part of it
  // keeps some of the clock in reserve in a long game.
  const double pool =
      std::max(left / 4.0, left + (increment > 0 ? 0.6 : 1.0) * (increment - overhead / 2.0) * (horizon - 1.0));
  // The share grows as the game goes on, since fewer moves remain and time left over at
  // the end is worth nothing. With this limit the clock still holds two increments after
  // move 110 at 2min+1s if every move takes 1.15 times its soft limit.
  const double share = rest_of_game
                           ? std::min(0.0235 + 0.0004 * move_number, 0.030)
                           : 0.75 / horizon;
  const double soft = std::min(pool * share, left * (moves_to_go == 1 ? 0.7 : 0.35));
  const double hard = std::min(soft * 5.0, left * 0.7);
  return {std::max(1, static_cast<int>(soft)), std::max(1, static_cast<int>(hard))};
}

// Scales the soft limit by what the search has seen so far.
class MoveDifficulty {
 public:
  // previous_score: from this side's last move, if has_previous.
  MoveDifficulty(bool has_previous, int previous_score)
      : has_previous_(has_previous), previous_score_(previous_score) {}

  // After each finished iteration. effort is the share of all nodes so far that
  // went on the best move.
  double update(bool same_best_move, int score, double effort) {
    stable_ = same_best_move ? std::min(stable_ + 1, 4) : 0;
    // Against three iterations ago and the last move, so one odd score matters less.
    int reference = count_ >= 3 ? scores_[count_ % 3] : score;
    if (has_previous_) reference = (reference + previous_score_) / 2;
    scores_[count_ % 3] = score;
    ++count_;

    constexpr std::array<double, 5> kStability = {1.6, 1.25, 1.05, 0.9, 0.8};
    const double falling = std::clamp(1.0 + (reference - score) / 120.0, 0.8, 1.5);
    const double spread = std::clamp(1.7 - 1.1 * effort, 0.6, 1.5);
    return std::clamp(kStability[stable_] * falling * spread, 0.35, 3.0);
  }

 private:
  bool has_previous_;
  int previous_score_;
  int stable_ = 0;
  int count_ = 0;
  std::array<int, 3> scores_{};
};

}  // namespace aurora
