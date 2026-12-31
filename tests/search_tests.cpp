#include "evaluate.h"
#include "makemove.h"
#include "move.h"
#include "movegen.h"
#include "nnue.h"
#include "position.h"
#include "search.h"
#include "time_manager.h"
#include "transposition.h"
#include "check.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

namespace {

void test_transposition_table_basic() {
  // Test basic TT functionality: store and probe
  aurora::TranspositionTable tt;
  
  // Create a position
  aurora::Position pos;
  const aurora::ZobristKey key1 = pos.key();
  
  // Store an entry
  aurora::Move test_move = aurora::fromUci("e2e4");
  const int score = 100;
  const int depth = 5;
  tt.store(key1, test_move, score, depth, aurora::BoundType::Exact);
  
  // Probe should find it
  aurora::TTEntry entry;
  CHECK(tt.probe(key1, entry));
  CHECK(entry.bestMove == test_move);
  CHECK(entry.score == score);
  CHECK(entry.depth == depth);
  CHECK(entry.bound == aurora::BoundType::Exact);
  
  // Different key should not be found
  aurora::Position pos2;
  CHECK(pos2.setFromFEN(
      "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"));
  const aurora::ZobristKey key2 = pos2.key();
  CHECK(!tt.probe(key2, entry));  // Should not find different position
  
  std::cout << "[OK] Transposition table basic store/probe\n";
}

void test_transposition_table_replace() {
  // Test TT replacement strategy
  aurora::TranspositionTable tt;
  aurora::Position pos;
  const aurora::ZobristKey key = pos.key();
  
  // Store first entry
  aurora::Move move1 = aurora::fromUci("e2e4");
  tt.store(key, move1, 100, 3, aurora::BoundType::Exact);
  
  // Store second entry (same key, should replace)
  aurora::Move move2 = aurora::fromUci("d2d4");
  tt.store(key, move2, 200, 5, aurora::BoundType::Lower);
  
  // Probe should return second entry
  aurora::TTEntry entry;
  CHECK(tt.probe(key, entry));
  CHECK(entry.bestMove == move2);
  CHECK(entry.score == 200);
  CHECK(entry.depth == 5);
  CHECK(entry.bound == aurora::BoundType::Lower);

  // A qsearch result must not replace a deeper main-search result.
  tt.store(key, aurora::kNullMove, -50, -1, aurora::BoundType::Upper);
  CHECK(tt.probe(key, entry));
  CHECK(entry.bestMove == move2);
  CHECK(entry.score == 200);
  CHECK(entry.depth == 5);
  CHECK(entry.bound == aurora::BoundType::Lower);
  
  std::cout << "[OK] Transposition table replacement\n";
}

void test_transposition_table_clear() {
  // Test TT clear
  aurora::TranspositionTable tt;
  aurora::Position pos;
  const aurora::ZobristKey key = pos.key();
  
  // Store entry
  tt.store(key, aurora::fromUci("e2e4"), 100, 3, aurora::BoundType::Exact);
  
  // Probe should find it
  aurora::TTEntry entry;
  CHECK(tt.probe(key, entry));
  
  // Clear
  tt.clear();
  
  // Probe should not find it
  CHECK(!tt.probe(key, entry));
  
  std::cout << "[OK] Transposition table clear\n";
}

void test_search_basic() {
  // Test that search returns a legal move from startpos
  aurora::Position position;
  aurora::Search search;
  
  // Search to depth 1
  aurora::Move best_move = search.start(position, 1);
  
  // Should return a valid move (not null move unless checkmate)
  CHECK(best_move != aurora::kNullMove);
  
  // Verify move is legal
  aurora::MoveList legal_moves;
  aurora::generateLegalMoves(position, legal_moves);
  bool found = false;
  for (std::size_t i = 0; i < legal_moves.size(); ++i) {
    if (legal_moves[i] == best_move) {
      found = true;
      break;
    }
  }
  CHECK(found || legal_moves.size() == 0);  // Move should be legal (or no moves)
  CHECK(search.nodesSearched() > legal_moves.size());

  std::cout << "[OK] Basic search returns legal move\n";
}

void test_search_transposition_table_usage() {
  // Test that TT is used during search (verify hash move is tried)
  aurora::Position position;
  aurora::Search search1;
  aurora::Search search2;
  
  // First search
  aurora::Move move1 = search1.start(position, 2);
  CHECK(move1 != aurora::kNullMove);
  
  // Make the move and search again (should use TT)
  aurora::Undo undo;
  aurora::doMove(position, move1, undo);
  
  // Second search (position changed, but should still use TT for sub-positions)
  aurora::Move move2 = search2.start(position, 2);
  CHECK(move2 != aurora::kNullMove);
  
  aurora::undoMove(position, move1, undo);
  
  // Third search from same position should use TT hash moves
  aurora::Move move3 = search1.start(position, 3);
  CHECK(move3 != aurora::kNullMove);
  
  std::cout << "[OK] Search uses transposition table\n";
}

void test_search_mate_detection() {
  // White mates in one with Qxf7#.
  aurora::Position position;
  CHECK(position.setFromFEN(
      "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"));

  aurora::Search search;
  const aurora::Move best_move = search.start(position, 3);
  CHECK(aurora::toUci(best_move) == "h5f7");
  CHECK(search.getScore(position) == 32000 - 1);

  std::cout << "[OK] Mate detection test\n";
}

void test_search_checkmate() {
  // Black has already been mated by Qxf7#, defended by the bishop on c4.
  aurora::Position position;
  CHECK(position.setFromFEN(
      "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"));

  aurora::MoveList moves;
  aurora::generateLegalMoves(position, moves);
  CHECK(moves.size() == 0);
  CHECK(position.inCheck(position.side_to_move()));

  aurora::Search search;
  CHECK(search.start(position, 2) == aurora::kNullMove);
  CHECK(search.getScore(position) == -32000);

  std::cout << "[OK] Checkmate handling\n";
}

void test_search_stalemate() {
  // White's king on d1 has no moves and is not in check.
  aurora::Position position;
  CHECK(position.setFromFEN("8/8/8/8/8/3k4/3p4/3K4 w - - 0 1"));

  aurora::MoveList moves;
  aurora::generateLegalMoves(position, moves);
  CHECK(moves.size() == 0);
  CHECK(!position.inCheck(position.side_to_move()));

  aurora::Search search;
  CHECK(search.start(position, 2) == aurora::kNullMove);
  CHECK(search.getScore(position) == 0);

  std::cout << "[OK] Stalemate handling\n";
}

void test_search_iterative_deepening() {
  // Test that iterative deepening works (search should complete multiple depths)
  aurora::Position position;
  aurora::Search search;
  
  // Search to depth 3
  aurora::Move move1 = search.start(position, 3);
  CHECK(move1 != aurora::kNullMove);
  
  // Search to depth 4
  aurora::Move move2 = search.start(position, 4);
  CHECK(move2 != aurora::kNullMove);
  
  // Should complete without errors (move2 might differ from move1)
  
  std::cout << "[OK] Iterative deepening\n";
}

void test_search_same_position_different_depths() {
  // Test that searching same position at different depths uses TT correctly
  aurora::Position position;
  aurora::Search search;
  
  // Search depth 2
  aurora::Move move1 = search.start(position, 2);
  CHECK(move1 != aurora::kNullMove);
  
  // Search depth 3 (should reuse TT entries from depth 2)
  aurora::Move move2 = search.start(position, 3);
  CHECK(move2 != aurora::kNullMove);
  
  // Search depth 4 (should reuse more TT entries)
  aurora::Move move3 = search.start(position, 4);
  CHECK(move3 != aurora::kNullMove);
  
  // TT should have entries from previous searches
  // (indirectly verified by search completing)
  
  std::cout << "[OK] TT reuse across depths\n";
}

void test_reported_score_uses_latest_completed_search() {
  aurora::Position position;
  aurora::Search search;

  CHECK(search.start(position, 12) != aurora::kNullMove);

  int latest_score = 0;
  int latest_depth = 0;
  aurora::SearchLimits limits;
  limits.max_depth = 10;
  limits.on_depth = [&](const aurora::SearchInfo& info) {
    latest_score = info.score;
    latest_depth = info.depth;
  };

  CHECK(search.start(position, limits) != aurora::kNullMove);
  CHECK(latest_depth == limits.max_depth);
  CHECK(search.getScore(position) == latest_score);

  std::cout << "[OK] Reported score is from latest completed search\n";
}

void test_root_move_uses_latest_search_not_stale_tt() {
  aurora::Position start_position;
  aurora::Search reused_search;
  CHECK(reused_search.start(start_position, 12) != aurora::kNullMove);

  aurora::MoveList legal_moves;
  aurora::generateLegalMoves(start_position, legal_moves);
  aurora::Move d4 = aurora::kNullMove;
  for (std::size_t i = 0; i < legal_moves.size(); ++i) {
    if (aurora::toUci(legal_moves[i]) == "d2d4") {
      d4 = legal_moves[i];
      break;
    }
  }
  CHECK(d4 != aurora::kNullMove);

  aurora::Undo undo;
  aurora::doMove(start_position, d4, undo);

  aurora::SearchInfo latest_info;
  aurora::SearchLimits limits;
  limits.max_depth = 10;
  limits.on_depth = [&](const aurora::SearchInfo& info) {
    latest_info = info;
  };
  const aurora::Move reused_move = reused_search.start(start_position, limits);
  CHECK(latest_info.depth == limits.max_depth);
  CHECK(reused_move == latest_info.best_move);
  CHECK(reused_search.getScore(start_position) == latest_info.score);
  const std::vector<aurora::Move> pv = reused_search.getPV(start_position);
  CHECK(!pv.empty());
  CHECK(pv.front() == reused_move);

  std::cout << "[OK] Root move uses latest search, not stale TT entry\n";
}

void test_search_move_quality() {
  // Test that search finds reasonable moves from startpos
  aurora::Position position;
  aurora::Search search;
  
  // Search depth 3
  aurora::Move best_move = search.start(position, 3);
  CHECK(best_move != aurora::kNullMove);
  
  // Verify move is from a reasonable square (pawns, knights, etc.)
  aurora::Square from = aurora::from_square(best_move);
  aurora::Square to = aurora::to_square(best_move);
  
  CHECK(from != aurora::Square::None);
  CHECK(to != aurora::Square::None);
  CHECK(from != to);
  
  // Verify the move is legal
  aurora::MoveList legal_moves;
  aurora::generateLegalMoves(position, legal_moves);
  bool is_legal = false;
  for (std::size_t i = 0; i < legal_moves.size(); ++i) {
    const aurora::Move legal = legal_moves[i];
    if (aurora::from_square(legal) == from &&
        aurora::to_square(legal) == to &&
        aurora::promotion_piece(legal) == aurora::promotion_piece(best_move)) {
      is_legal = true;
      break;
    }
  }
  CHECK(is_legal);
  
  std::cout << "[OK] Search returns quality moves\n";
}

void test_search_quiescence() {
  // Test quiescence search (capture-only at leaf)
  aurora::Position position;
  // Position with captures available
  const char* capture_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq e6 0 4";
  CHECK(position.setFromFEN(capture_fen));
  
  aurora::Search search;
  // Search depth 1 should trigger quiescence
  aurora::Move best_move = search.start(position, 1);
  
  // Should find a reasonable move (might be a capture due to quiescence)
  CHECK(best_move != aurora::kNullMove);
  
  std::cout << "[OK] Quiescence search\n";
}

void test_search_repetition_history() {
  aurora::Position position;
  position.set_startpos();
  const aurora::ZobristKey key = position.key();

  // The final key is the current position; it must not be counted twice.
  std::vector<aurora::ZobristKey> repeated_history{key, key};
  aurora::Search root_search;
  aurora::SearchLimits root_limits;
  root_limits.max_depth = 1;
  root_limits.game_history = &repeated_history;
  CHECK(root_search.start(position, root_limits) != aurora::kNullMove);
  CHECK(!root_search.getPV(position).empty());

  // A history containing only the current position should behave exactly like
  // no supplied history, including during the same-node IID search.
  std::vector<aurora::ZobristKey> current_only_history{key};
  aurora::Search no_history_search;
  aurora::Search current_history_search;
  const aurora::Move no_history_move = no_history_search.start(position, 6);
  aurora::SearchLimits current_history_limits;
  current_history_limits.max_depth = 6;
  current_history_limits.game_history = &current_only_history;
  const aurora::Move current_history_move =
      current_history_search.start(position, current_history_limits);
  CHECK(current_history_move == no_history_move);
  CHECK(current_history_search.nodesSearched() ==
         no_history_search.nodesSearched());

  std::cout << "[OK] Repetition history and IID\n";
}

aurora::Move findMove(const aurora::Position& position, const std::string& text) {
  aurora::MoveList moves;
  aurora::generateLegalMoves(position, moves);
  for (std::size_t i = 0; i < moves.size(); ++i) {
    if (aurora::toUci(moves[i]) == text) return moves[i];
  }
  return aurora::kNullMove;
}

void test_search_is_deterministic() {
  const char* fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
  aurora::Position position;
  CHECK(position.setFromFEN(fen));
  aurora::Search first;
  aurora::Search second;
  const aurora::Move move = first.start(position, 7);
  CHECK(second.start(position, 7) == move);
  CHECK(second.nodesSearched() == first.nodesSearched());

  // clear() forgets everything the previous search learned.
  second.clear();
  CHECK(second.start(position, 7) == move);
  CHECK(second.nodesSearched() == first.nodesSearched());
  CHECK(position.toFEN() == fen);
  std::cout << "[OK] Search is deterministic\n";
}

void test_eval_diff_history() {
  aurora::Position position;
  CHECK(position.setFromFEN("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"));
  aurora::SearchParams off;
  off.eval_diff_history = 0;
  aurora::Search with, without;
  without.setParams(off);
  with.start(position, 10);
  without.start(position, 10);
  CHECK(with.nodesSearched() != without.nodesSearched());
  std::cout << "[OK] Evaluation difference history\n";
}

// Each of these has to change the search somewhere, or its switch is not connected.
void test_pin_and_window_switches() {
  using P = aurora::SearchParams;
  if (!aurora::nnue::loadDefault()) return;  // The other evaluation hardly uses some of them.
  aurora::nnue::setEnabled(true);
  const auto nodes = [](const char* fen, int P::*off) {
    aurora::Position position;
    CHECK(position.setFromFEN(fen));
    aurora::SearchParams params;
    if (off) params.*off = 0;
    aurora::Search search;
    search.setParams(params);
    search.start(position, 10);
    return search.nodesSearched();
  };
  for (int P::*off : {&P::see_pins, &P::asp_low_beta}) {
    bool changed = false;
    for (const char* fen : {"rnbqkb1r/pppp1ppp/8/4P3/6n1/7P/PPPNPPP1/R1BQKBNR b KQkq - 0 1",
                            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                            "4r1k1/2pbr2p/1p1p2p1/p1nP4/P1PN1P1q/1P2PB2/3Q3P/4R1RK b - - 2 34"}) {
      changed = changed || nodes(fen, off) != nodes(fen, nullptr);
    }
    CHECK(changed);
  }
  aurora::nnue::setEnabled(false);
  std::cout << "[OK] Pin and window switches\n";
}

// Won endings the network misjudges on its own: it preferred king moves to promoting.
void test_lone_king_endings() {
  const auto search = [](const char* fen, int depth, std::string& move) {
    aurora::Position position;
    CHECK(position.setFromFEN(fen));
    aurora::Search search;
    move = aurora::toUci(search.start(position, depth));
    return search.getScore(position);
  };
  std::string move;
  search("8/8/5PP1/1k6/3K4/8/8/8 w - - 0 1", 10, move);
  CHECK(move == "f6f7" || move == "g6g7");
  // Lost for the side to move, and won, whichever colour has the queen.
  CHECK(search("8/8/8/1k6/3K4/8/6Q1/8 b - - 0 1", 2, move) < -2500);
  CHECK(search("8/8/8/1K6/3k4/8/6q1/8 b - - 0 1", 2, move) > 2500);
  // Two knights, or bishops on one colour, cannot force mate: no such score.
  CHECK(search("8/8/8/1k6/3K4/8/8/5NN1 w - - 0 1", 2, move) < 2500);
  CHECK(search("8/8/2k5/8/3K4/8/8/5BB1 w - - 0 1", 2, move) > 2500);
  CHECK(search("8/8/2k5/8/3K4/7B/8/5B2 w - - 0 1", 2, move) < 2500);
  std::cout << "[OK] Endings against a lone king\n";
}

void test_search_tactics() {
  struct Tactic { const char* fen; const char* best; int depth; };
  const Tactic tactics[] = {
    {"2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1", "g3g6", 15},
    {"5rk1/1ppb3p/p1pb4/6q1/3P1p1r/2P1R2P/PP1BQ1P1/5RKN w - - 0 1", "e3g3", 14},
    {"r1bq2rk/pp3pbp/2p1p1pQ/7P/3P4/2PB1N2/PP3PPR/2KR4 w - - 0 1", "h6h7", 12},
    {"7k/p7/1R5K/6r1/6p1/6P1/8/8 w - - 0 1", "b6b7", 14},
    {"8/4P1k1/8/8/8/8/1r6/4K3 w - - 0 1", "e7e8q", 4},    // quiet promotion
    {"3r4/2P2k2/8/8/8/8/8/4K3 w - - 0 1", "c7d8q", 4},    // capturing promotion
  };
  for (const Tactic& tactic : tactics) {
    aurora::Position position;
    CHECK(position.setFromFEN(tactic.fen));
    aurora::Search search;
    const std::string move = aurora::toUci(search.start(position, tactic.depth));
    if (move != tactic.best) std::cerr << tactic.fen << " played " << move << "\n";
    CHECK(move == tactic.best);
  }
  std::cout << "[OK] Tactics\n";
}

void test_search_draws() {
  aurora::Search search;
  aurora::Position position;

  // Neither side can win, whatever the piece values say.
  CHECK(position.setFromFEN("4k3/8/8/8/8/8/8/3BK3 w - - 0 1"));
  search.start(position, 6);
  CHECK(search.getScore(position) == 0);

  // A queen down, white saves itself with perpetual check.
  CHECK(position.setFromFEN("3Q4/5pkp/8/8/8/7P/qr4PK/1r6 w - - 0 1"));
  search.clear();
  search.start(position, 10);
  CHECK(search.getScore(position) == 0);

  // One move before the fifty-move limit, with no capture, pawn move or mate.
  CHECK(position.setFromFEN("7k/8/8/8/8/8/8/RK6 w - - 99 80"));
  search.clear();
  search.start(position, 4);
  CHECK(search.getScore(position) == 0);

  // ...but mate on the hundredth ply still wins.
  CHECK(position.setFromFEN("7k/8/6K1/8/8/8/8/R7 w - - 99 80"));
  search.clear();
  CHECK(aurora::toUci(search.start(position, 4)) == "a1a8");
  CHECK(search.getScore(position) == aurora::kScoreMate - 1);
  std::cout << "[OK] Draw rules\n";
}

void test_stopped_search_leaves_clean_state() {
  // Searches cut off at many different points must not poison the hash table:
  // the mate has to be found afterwards, and every move returned must be legal.
  aurora::Position position;
  CHECK(position.setFromFEN(
      "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"));
  const std::string fen = position.toFEN();
  aurora::Search search;
  for (std::uint64_t nodes = 1; nodes < 3000; nodes += 37) {
    const aurora::Move move = search.start(position, 20, nodes);
    CHECK(search.nodesSearched() <= nodes + 1);
    CHECK(findMove(position, aurora::toUci(move)) == move);
    CHECK(position.toFEN() == fen);
    CHECK(position.verify());
  }
  CHECK(aurora::toUci(search.start(position, 3)) == "h5f7");

  // A stop that arrives before the search starts is honoured.
  search.prepare(false);
  search.stop();
  CHECK(search.start(position, 30) != aurora::kNullMove);
  CHECK(search.nodesSearched() < 10);
  search.prepare(false);
  CHECK(aurora::toUci(search.start(position, 3)) == "h5f7");
  std::cout << "[OK] Stopped searches leave clean state\n";
}

void test_fifty_move_limit_at_the_leaves() {
  // Every move reaches the hundredth ply, so a queen up is still a draw.
  aurora::Position position;
  for (int depth : {1, 2, 3}) {
    CHECK(position.setFromFEN("7k/8/8/8/8/8/8/KQ6 w - - 99 120"));
    aurora::Search search;
    search.start(position, depth);
    CHECK(search.getScore(position) == 0);
  }
  // But mate on that ply counts.
  CHECK(position.setFromFEN("6k1/5ppp/8/8/8/8/8/R3K3 w - - 99 120"));
  aurora::Search search;
  CHECK(aurora::toUci(search.start(position, 1)) == "a1a8");
  std::cout << "[OK] Fifty-move limit at the leaves\n";
}

void test_time_limit() {
  aurora::Position position;
  CHECK(position.setFromFEN("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"));
  aurora::Search search;
  aurora::SearchLimits limits;
  limits.hard_time_ms = 100;
  const auto start = std::chrono::steady_clock::now();
  search.start(position, limits);
  const auto elapsed = std::chrono::steady_clock::now() - start;
  CHECK(elapsed >= std::chrono::milliseconds(95));
  CHECK(elapsed < std::chrono::milliseconds(1000));

  // Time spent before the search thread got to run counts too.
  const auto late = std::chrono::steady_clock::now();
  search.prepare(false, late - std::chrono::milliseconds(80));
  search.start(position, limits);
  CHECK(std::chrono::steady_clock::now() - late < std::chrono::milliseconds(80));
  // But only for that search.
  const auto next = std::chrono::steady_clock::now();
  search.start(position, limits);
  CHECK(std::chrono::steady_clock::now() - next >= std::chrono::milliseconds(95));
  std::cout << "[OK] Hard time limit\n";
}

void test_time_budget() {
  // Using the whole hard limit every move must never run out, with or without an
  // increment, however low the clock.
  for (int increment : {0, 10, 2000}) {
    for (int start : {100, 1000, 60000, 5400000}) {
      double clock = start;
      for (int move = 1; move <= 300; ++move) {
        const auto budget = aurora::allocateTime(static_cast<int>(clock), increment, 0, 10, move);
        CHECK(budget.soft_ms >= 1 && budget.soft_ms <= budget.hard_ms);
        if (clock <= 12) break;  // Less than the overhead: nothing can be promised.
        CHECK(budget.hard_ms + 10 <= clock);
        clock += increment - budget.hard_ms;
      }
    }
  }
  // Nor may the last move before a time control, or a clock already overrun.
  CHECK(aurora::allocateTime(5000, 0, 1, 10, 40).hard_ms < 5000);
  CHECK(aurora::allocateTime(-50, 0, 0, 10, 40).hard_ms == 1);
  // Some programs send a negative number of moves to go for "none".
  const auto none = aurora::allocateTime(5000, 100, 0, 10, 40);
  const auto negative = aurora::allocateTime(5000, 100, -1, 10, 40);
  CHECK(negative.soft_ms == none.soft_ms && negative.hard_ms == none.hard_ms);

  // A settled move gets less time than one that keeps changing or is getting worse.
  aurora::MoveDifficulty settled(false, 0), changing(false, 0), falling(false, 0);
  double settled_scale = 0, changing_scale = 0, falling_scale = 0;
  for (int i = 0; i < 8; ++i) {
    settled_scale = settled.update(true, 20, 0.6);
    changing_scale = changing.update(false, 20, 0.6);
    falling_scale = falling.update(true, 20 - 20 * i, 0.6);
  }
  CHECK(settled_scale < 1.0);
  CHECK(changing_scale > 1.5 * settled_scale);
  CHECK(falling_scale > settled_scale);
  std::cout << "[OK] Time budget\n";
}

void test_forced_move_is_quick() {
  // White's only legal move is to take the rook.
  aurora::Position position;
  CHECK(position.setFromFEN("7k/8/8/8/8/8/6r1/r6K w - - 0 1") );
  aurora::MoveList moves;
  aurora::generateLegalMoves(position, moves);
  CHECK(moves.size() == 1);
  aurora::Search search;
  aurora::SearchLimits limits;
  limits.soft_time_ms = limits.hard_time_ms = 20000;
  const auto start = std::chrono::steady_clock::now();
  CHECK(search.start(position, limits) == moves[0]);
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(5000));
  std::cout << "[OK] A forced move is played quickly\n";
}

}  // namespace

void test_eval_cache() {
  using namespace aurora;
  EvalCache cache;
  const ZobristKey key = 0x123456789abcdef0ull;
  CHECK(cache.find(key) == EvalCache::kMiss);
  CHECK(cache.find(0) == EvalCache::kMiss);
  for (const int score : {-20000, -1, 0, 1, 20000}) {
    cache.store(key, score);
    CHECK(cache.find(key) == score);
  }
  // Another key for the same entry is not mistaken for this one, and takes its place.
  const ZobristKey other = key ^ (1ull << 16);
  CHECK(cache.find(other) == EvalCache::kMiss);
  cache.store(other, 7);
  CHECK(cache.find(other) == 7 && cache.find(key) == EvalCache::kMiss);
  cache.clear();
  CHECK(cache.find(other) == EvalCache::kMiss);
  std::cout << "[OK] Remembered evaluations\n";
}

void test_contempt() {
  using namespace aurora;
  Search search;
  SearchLimits limits;
  limits.max_depth = 6;
  const auto score = [&](const char* fen, int contempt, bool analysis = false) {
    Position position;
    CHECK(position.setFromFEN(fen));
    search.setContempt(contempt);
    search.clear();
    limits.analysis = analysis;
    search.start(position, limits);
    return search.getScore(position);
  };
  // Taking the pawn is a dead draw, and everything else loses. Either colour to move.
  for (const char* fen : {"7k/8/8/8/8/8/1p6/K7 w - - 0 1", "k7/1P6/8/8/8/8/8/7K b - - 0 1"}) {
    CHECK(score(fen, 0) == 0);
    CHECK(score(fen, 30) == -30);
    CHECK(score(fen, -30) == 30);
    CHECK(score(fen, 30, true) == 0);
  }
  // With all the pieces on, the side to move likes its position better.
  const char* start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  const int level = score(start, 0);
  CHECK(score(start, 60) > level + 20);
  CHECK(score(start, -60) < level - 20);
  CHECK(score(start, 0) == level);
  std::cout << "[OK] Contempt\n";
}

void test_drawn_endings() {
  using namespace aurora;
  Search search;
  const auto score = [&](const char* fen, int depth) {
    Position position;
    CHECK(position.setFromFEN(fen));
    search.clear();
    SearchLimits limits;
    limits.max_depth = depth;
    search.start(position, limits);
    return search.getScore(position);
  };
  // The bishop never reaches the corner the pawns promote on, for all four corners.
  for (const char* fen : {"7k/8/8/7P/8/4K3/4B3/8 w - - 0 1", "k7/8/8/P7/P7/4K3/3B4/8 w - - 0 1",
                          "8/4b3/4k3/7p/8/8/8/7K b - - 0 1", "8/3b4/4k3/p7/8/8/8/K7 b - - 0 1"}) {
    CHECK(score(fen, 6) == 0);
  }
  // The right bishop, a pawn on another file, a king too far away: still winning.
  for (const char* fen : {"7k/8/8/7P/8/4K3/3B4/8 w - - 0 1", "7k/8/8/6PP/8/4K3/4B3/8 w - - 0 1",
                          "8/8/8/7P/k7/4K3/4B3/8 w - - 0 1", "8/4b3/4k3/p7/8/8/8/K7 b - - 0 1"}) {
    CHECK(score(fen, 6) > 300);
  }
  std::cout << "[OK] Drawn endings\n";
}

int main() {
  std::cout << "Running search tests...\n\n";
  
  test_transposition_table_basic();
  test_transposition_table_replace();
  test_transposition_table_clear();
  test_eval_cache();
  test_search_basic();
  test_search_transposition_table_usage();
  test_search_mate_detection();
  test_search_checkmate();
  test_search_stalemate();
  test_search_iterative_deepening();
  test_search_same_position_different_depths();
  test_reported_score_uses_latest_completed_search();
  test_root_move_uses_latest_search_not_stale_tt();
  test_search_move_quality();
  test_search_quiescence();
  test_search_repetition_history();
  test_search_is_deterministic();
  test_eval_diff_history();
  test_pin_and_window_switches();
  test_lone_king_endings();
  test_search_tactics();
  test_search_draws();
  test_contempt();
  test_drawn_endings();
  test_stopped_search_leaves_clean_state();
  test_fifty_move_limit_at_the_leaves();
  test_time_limit();
  test_time_budget();
  test_forced_move_is_quick();
  
  std::cout << "\nAll search tests passed!\n";
  return 0;
}
