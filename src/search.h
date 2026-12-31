#pragma once

#include "eval_cache.h"
#include "large_pages.h"
#include "move.h"
#include "params.h"
#include "position.h"
#include "transposition.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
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
  bool analysis = false;        // Judge the position for its own sake: no contempt.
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
  std::uint64_t nodesSearched() const;  // By all threads.
  void setParams(const SearchParams& params);
  const SearchParams& params() const { return params_; }
  std::vector<Move> getPV(const Position& position) const;

  // How many centipawns worse than level a draw is for the side that is to move at the
  // root, who also gets up to as much added to its evaluation, more with more pieces left.
  // Below 0, that side is content with a draw. Not while a search is running.
  void setContempt(int centipawns);
  int contempt() const { return contempt_; }

  // These three may be called from another thread. start() never clears a stop
  // request itself, so one that arrives before the search thread gets going is
  // not lost; call prepare() before launching the thread instead.
  // The time limits count from `since`, such as when the command arrived: on a busy
  // computer the thread may start much later.
  void prepare(bool ponder) {
    stop_requested_ = false;
    pondering_ = ponder;
  }
  void prepare(bool ponder, std::chrono::steady_clock::time_point since) {
    prepare(ponder);
    clock_start_ = since.time_since_epoch().count();
    clock_started_ = true;
  }
  void stop() { stop_requested_ = true; }
  // The pondered move was played: the time limits start counting now.
  void ponderHit() {
    clock_start_ = Clock::now().time_since_epoch().count();
    pondering_ = false;
  }

  // Not while a search is running.
  void setThreads(int count);
  void resizeTT(std::size_t mb) { tt_->resize(mb); }
  // Forget everything learned from earlier searches.
  void clear();

 private:
  explicit Search(std::shared_ptr<TranspositionTable> tt);  // A helper thread's search.
  Move iterate(Position& position, const SearchLimits& limits, int first_depth);
  void clearHistories();
  // Only this thread writes the counter, so it needs no read-modify-write.
  std::uint64_t countNode() {
    const std::uint64_t nodes = nodes_searched_.load(std::memory_order_relaxed) + 1;
    nodes_searched_.store(nodes, std::memory_order_relaxed);
    return nodes;
  }

  using Clock = std::chrono::steady_clock;
  struct ScoredMove {
    Move move;
    int score;
  };

  // Quiet history: [color][threat][from * 64 + to], where threat is 2 if the
  // opponent attacks the from square, plus 1 if it attacks the to square.
  std::array<std::array<std::array<std::int16_t, 4096>, 4>, 2> history_{};

  // Capture history: [piece][to][captured_type]
  std::array<std::array<std::array<std::int16_t, 6>, 64>, 12> capture_history_{};

  static constexpr int kLmrMaxDepth = 64;
  static constexpr int kLmrMaxMoves = 64;
  std::array<std::array<int, kLmrMaxMoves>, kLmrMaxDepth> lmr_table_{};  // In 1024ths of a ply.

  // What the search knows about each position on the current line.
  struct Stack {
    int static_eval = 0;
    Move move = kNullMove;      // Played from here; kNullMove for a null move.
    Move excluded = kNullMove;  // Left out while testing whether it is singular.
    int pawn_slot = 0;          // Row of the pawn history.
    int reduction = 0;          // Plies the parent took off this node's search.
    int cutoffs = 0;            // Beta cutoffs so far among the parent's children.
    int double_extensions = 0;  // Extensions of 2 or more on the line to here.
    Bitboard threats = 0;       // Squares the opponent attacks (0 if not used).
    bool in_check = false;
    bool tt_pv = false;         // A PV node now, or the hash table says it was one.
  };
  std::array<Stack, kMaxPly> stack_{};

  // How good a quiet move [piece][to] was after an earlier move [piece][to].
  using PieceTo = std::array<std::array<std::int16_t, 64>, 12>;
  LargePageVector<std::array<PieceTo, 64>> continuation_;

  // How good a quiet move [piece][to] was with this pawn structure.
  static constexpr std::size_t kPawnHistorySize = 1024;
  LargePageVector<PieceTo> pawn_history_;

  // How far off the static evaluation has been, by side to move and by features
  // of the position: the pawns, White's pieces, Black's pieces, the minor pieces
  // and kings, and the major pieces and kings.
  static constexpr std::size_t kCorrectionSize = 16384;
  static constexpr int kCorrectionMax = 1024;
  using CorrectionTable = std::array<std::array<std::int16_t, kCorrectionSize>, 2>;
  LargePageVector<CorrectionTable> correction_;
  // The same by the move that led here: [side to move][piece][to].
  std::array<std::array<std::array<std::int16_t, 64>, 12>, 2> continuation_correction_{};

  // Keys of every position before the current one, from the game and then from
  // the line being searched.
  std::vector<ZobristKey> key_history_;
  // Nodes spent below each root move this search, by [from * 64 + to].
  std::array<std::uint64_t, 4096> root_effort_{};
  // The root move to search first: the best so far. The hash table's may be one that only
  // failed low by the least.
  Move root_first_ = kNullMove;
  // The last root move to raise alpha, so an unfinished iteration is not wasted.
  Move root_raised_ = kNullMove;

  std::shared_ptr<TranspositionTable> tt_;
  EvalCache eval_cache_;
  std::uint32_t eval_cache_network_ = 0;  // The network whose scores it holds.
  std::vector<std::unique_ptr<Search>> helpers_;
  std::atomic<std::uint64_t> nodes_searched_{0};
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
  int root_depth_ = 0;  // Of the current iteration.
  // Added to each side's evaluation: see SearchParams::optimism.
  std::array<int, 2> optimism_{};
  int contempt_ = 0;
  std::array<int, 2> draw_score_{};  // What a draw is worth to each side in this search.
  // Set once this search must unwind. Scores returned after that are meaningless
  // and must not reach the hash table or the move-ordering tables.
  bool aborted_ = false;
  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> pondering_{false};
  std::atomic<Clock::rep> clock_start_{0};
  bool clock_started_ = false;  // By prepare(), so start() must leave it alone.
  std::uint64_t next_clock_check_ = 0;  // The node count at which to look at the clock.

  class MovePicker;

  int negamax(Position& position, int depth, int alpha, int beta, int ply,
              bool allow_null, bool cut_node);
  int quiescence(Position& position, int alpha, int beta, int ply);

  // Sliders that pin a piece to each side's king, for the last position see() met.
  struct Pins {
    ZobristKey key = 0;
    std::array<bool, 2> known{};
    std::array<Bitboard, 2> pinners{};
  };
  mutable Pins pins_;
  // The pieces of `color` that may not capture on `to`, with `occ` still on the board.
  Bitboard pinnedAwayFrom(const Position& position, Color color, int to, Bitboard occ) const;

  void makeMove(Position& position, Move move, Undo& undo);
  void unmakeMove(Position& position, Move move, const Undo& undo);

  bool shouldAbort();
  bool outOfTime(std::uint64_t nodes);
  int drawScore(const Position& position) const {
    return kScoreDraw + draw_score_[static_cast<int>(position.side_to_move())];
  }
  bool isRepetition(const Position& position, int ply) const;
  // Whether the side to move can repeat an earlier position of the line in one move.
  bool hasUpcomingRepetition(const Position& position, int ply) const;
  // Every square `color` attacks.
  Bitboard attackedBy(const Position& position, Color color) const;
  int threatIndex(Move move, int ply) const;
  void findThreats(const Position& position, int ply);  // Into the stack.
  // Material won by the move and the exchanges that follow on its square.
  // Quiet moves count only when quiet_too is set; otherwise they score 0.
  int see(const Position& position, Square from, Square to, bool quiet_too = false) const;
  Bitboard allAttackers(const Position& position, int sq, Bitboard occ) const;

  static int scoreTactical(Move move, int see_score);
  void startNewSearch();
  void buildLmrTable();
  void updateQuietHistories(Color color, Move move, int bonus, int ply);
  void updateContinuation(Move move, int bonus, int ply);
  std::int16_t& captureHistory(Move move) {
    return capture_history_[static_cast<int>(moved_piece(move))][square_index(to_square(move))]
                           [static_cast<int>(piece_type_of(captured_piece(move)))];
  }
  void findPawnSlot(const Position& position, int ply);  // Into the stack.
  int quietHistory(Color color, Move move, int ply) const;
  std::array<std::size_t, 5> correctionSlots(const Position& position) const;
  int rawEvaluation(const Position& position);
  int evaluateCorrected(const Position& position, int ply);
  // `correction`, if given, is set to the learned part of the change.
  int corrected(const Position& position, int raw, int ply, int* correction = nullptr) const;
  void updateCorrection(const Position& position, int difference, int depth, int ply);
  void updateCaptureHistory(Move move, int depth, bool good);
  void updateCutoffTables(Color color, Move move, int depth, int ply);
  int elapsedMs() const;  // As the time limits see it.
};

}  // namespace aurora
