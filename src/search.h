#pragma once

#include "move.h"
#include "params.h"
#include "position.h"
#include "transposition.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <vector>

namespace aurora {

struct Undo;

// Deepest iteration, and the furthest the main search goes from the root.
constexpr int kMaxDepth = 64;
// Furthest any line goes, including quiescence search.
constexpr int kMaxPly = 128;

constexpr int kScoreDraw = 0;
constexpr int kScoreMate = 32000;  // Mate in n plies scores kScoreMate - n.
constexpr int kScoreInfinity = 33000;
constexpr int kMateThreshold = kScoreMate - kMaxPly;

constexpr bool isMateScore(int score) {
  return score >= kMateThreshold || score <= -kMateThreshold;
}

// Moves until mate, negative when the side to move is being mated.
constexpr int mateInMoves(int score) {
  return score > 0 ? (kScoreMate - score + 1) / 2 : -(kScoreMate + score + 1) / 2;
}

struct SearchInfo {
  int depth = 0;
  int score = 0;
  std::uint64_t nodes = 0;
  int elapsed_ms = 0;
  int hashfull = 0;
  Move best_move = kNullMove;
  std::vector<Move> pv;
};

using SearchCallback = std::function<void(const SearchInfo&)>;

struct SearchLimits {
  int max_depth = kMaxDepth;
  std::uint64_t max_nodes = 0;  // 0 = no limit, here and below
  int hard_time_ms = 0;         // Abort the search at this point.
  int soft_time_ms = 0;         // Do not start another iteration near this point.
  int mate_in = 0;              // Stop once a mate in this many moves is found.
  std::vector<Move> search_moves;  // Only consider these root moves, if any.
  const std::vector<ZobristKey>* game_history = nullptr;
  SearchCallback on_depth = nullptr;
};

class Search {
 public:
  Search();
  ~Search();

  // Returns kNullMove only if there is no legal move.
  Move start(Position& position, const SearchLimits& limits);

  // Backwards-compatible overload
  Move start(Position& position,
             int maxDepth = kMaxDepth,
             std::uint64_t maxNodes = 0,
             int maxTimeMs = 0);

  int getScore(const Position& position) const;
  std::uint64_t nodesSearched() const { return nodes_searched_; }
  void setParams(const SearchParams& params);
  const SearchParams& params() const { return params_; }
  std::vector<Move> getPV(const Position& position) const;

  // These three may be called from another thread. start() never clears a stop
  // request itself, so one that arrives before the search thread gets going is
  // not lost; call prepare() before launching the thread instead.
  void prepare(bool ponder) {
    stop_requested_ = false;
    pondering_ = ponder;
  }
  void stop() { stop_requested_ = true; }
  // The pondered move was played: the time limits start counting now.
  void ponderHit() {
    clock_start_ = Clock::now().time_since_epoch().count();
    pondering_ = false;
  }

  void resizeTT(std::size_t mb) { tt_.resize(mb); }
  // Forget everything learned from earlier searches.
  void clear();

 private:
  using Clock = std::chrono::steady_clock;
  struct ScoredMove {
    Move move;
    int score;
  };

  std::array<std::array<Move, 2>, kMaxDepth> killers_{};

  // Quiet history: [color][from * 64 + to]
  std::array<std::array<int, 4096>, 2> history_{};

  // Countermove: [piece][to_square] -> refutation move
  std::array<std::array<Move, 64>, 12> countermove_{};

  // Capture history: [piece][to][captured_type]
  std::array<std::array<std::array<int, 6>, 64>, 12> capture_history_{};

  static constexpr int kLmrMaxDepth = 64;
  static constexpr int kLmrMaxMoves = 64;
  std::array<std::array<int, kLmrMaxMoves>, kLmrMaxDepth> lmr_table_{};
  std::array<int, kMaxDepth> eval_stack_{};

  // Keys of every position before the current one, from the game and then from
  // the line being searched.
  std::vector<ZobristKey> key_history_;

  TranspositionTable tt_;
  std::uint64_t nodes_searched_ = 0;
  ZobristKey last_score_key_ = 0;
  int last_completed_score_ = 0;
  Move root_best_move_ = kNullMove;
  Move last_root_move_ = kNullMove;
  bool last_score_valid_ = false;
  std::vector<Move> root_moves_;

  SearchParams params_{};
  std::uint64_t max_nodes_ = 0;
  int hard_time_ms_ = 0;
  // Looking for a mate in n: no pruning or reductions, which can miss quiet moves
  // and zugzwang.
  bool full_width_ = false;
  // Set once this search must unwind. Scores returned after that are meaningless
  // and must not reach the hash table or the move-ordering tables.
  bool aborted_ = false;
  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> pondering_{false};
  std::atomic<Clock::rep> clock_start_{0};

  int negamax(Position& position, int depth, int alpha, int beta, int ply,
              Move prev_move, bool allow_null);
  int quiescence(Position& position, int alpha, int beta, int qdepth, int ply);

  void makeMove(Position& position, Move move, Undo& undo);
  void unmakeMove(Position& position, Move move, const Undo& undo);

  bool shouldAbort();
  bool isRepetition(const Position& position, int ply) const;
  int see(const Position& position, Square from, Square to) const;
  Bitboard allAttackers(const Position& position, int sq, Bitboard occ) const;

  static int scoreTactical(Move move, int see_score);
  void startNewSearch();
  void buildLmrTable();
  void updateHistory(Color color, Move move, int bonus);
  void updateCaptureHistory(Move move, int depth);
  void updateCutoffTables(Color color, Move move, Move prev_move, int depth, int ply);
  int elapsedMs() const;  // As the time limits see it.
};

}  // namespace aurora
