#include "uci.h"

#include "evaluate.h"
#include "move.h"
#include "movegen.h"
#include "nnue.h"
#include "position.h"
#include "search.h"
#include "time_manager.h"
#include "version.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>

namespace aurora {

namespace {

constexpr int kMaxThreads = 256;
constexpr int kDefaultMoveOverhead = 10;

// Finds the legal move written as `text`, or kNullMove.
Move parseLegalMove(const Position& position, const std::string& text) {
  MoveList legal_moves;
  generateLegalMoves(position, legal_moves);
  for (std::size_t i = 0; i < legal_moves.size(); ++i) {
    if (toUci(legal_moves[i]) == text) {
      return legal_moves[i];
    }
  }
  return kNullMove;
}

std::string formatInfo(const SearchInfo& info) {
  std::ostringstream out;
  out << "info depth " << info.depth << " score ";
  if (isMateScore(info.score)) {
    out << "mate " << mateInMoves(info.score);
  } else {
    out << "cp " << info.score;
  }
  out << " nodes " << info.nodes
      << " nps " << info.nodes * 1000 / static_cast<std::uint64_t>(std::max(1, info.elapsed_ms))
      << " hashfull " << info.hashfull
      << " time " << info.elapsed_ms;
  if (!info.pv.empty()) {
    out << " pv";
    for (const Move move : info.pv) {
      out << ' ' << toUci(move);
    }
  }
  return out.str();
}

}  // namespace

Uci::Uci() : Uci(std::cin, std::cout) {}

Uci::Uci(std::istream& in, std::ostream& out) : in_(in), out_(out) {
  game_keys_.push_back(position_.key());
  nnue::loadDefault();
  nnue::setEnabled(true);
}

// Without it the engine still plays, but far worse, so it must not go unnoticed.
void Uci::warnWithoutNetwork() {
  if (nnue::isLoaded()) return;
  send("info string WARNING: the built-in network does not fit this build, so NNUE is off and "
       "play is much weaker. Delete CMakeCache.txt in the build folder and build again.");
}

Uci::~Uci() {
  waitForSearch();
}

void Uci::send(const std::string& line) {
  const std::lock_guard<std::mutex> lock(output_mutex_);
  out_ << line << std::endl;
}

void Uci::releaseBestMove() {
  {
    const std::lock_guard<std::mutex> lock(hold_mutex_);
    hold_best_move_ = false;
  }
  hold_changed_.notify_all();
}

void Uci::waitForSearch() {
  if (search_thread_.joinable()) {
    search_.stop();
    releaseBestMove();
    search_thread_.join();
  }
}

void Uci::run() {
  std::string line;
  while (std::getline(in_, line)) {
    if (debug_) {
      std::cerr << "UCI received: " << line << std::endl;
    }
    if (handleCommand(line)) {
      break;  // quit command
    }
  }
  waitForSearch();
}

bool Uci::handleCommand(const std::string& line) {
  // Without the end of a Windows line, or spaces that would become part of an option's value.
  std::istringstream iss(line.substr(0, line.find_last_not_of(" \t\r\n") + 1));
  std::string command;
  if (!(iss >> command)) {
    return false;
  }

  if (command == "uci") {
    handleUci();
  } else if (command == "isready") {
    // Must be answered straight away, and must not disturb a running search.
    send("readyok");
  } else if (command == "ucinewgame") {
    handleUciNewGame();
  } else if (command == "position") {
    handlePosition(iss);
  } else if (command == "go") {
    handleGo(iss);
  } else if (command == "setoption") {
    handleSetOption(iss);
  } else if (command == "stop") {
    waitForSearch();
  } else if (command == "ponderhit") {
    // Keep searching, now on the clock.
    search_.ponderHit();
    releaseBestMove();
  } else if (command == "quit") {
    waitForSearch();
    return true;
  } else if (command == "debug") {
    handleDebug(iss);
  } else if (command == "print") {
    handlePrint();  // Debug: print internal state
  } else if (debug_) {
    std::cerr << "Unknown UCI command: " << command << std::endl;
  }
  return false;
}

void Uci::handleUci() {
  send(std::string("id name ") + kEngineName + " " + kEngineVersion);
  send(std::string("id author ") + kEngineAuthor);
  send("option name Hash type spin default 64 min 1 max 4096");
  send("option name Threads type spin default 1 min 1 max " + std::to_string(kMaxThreads));
  send("option name Move Overhead type spin default " + std::to_string(kDefaultMoveOverhead) +
       " min 0 max 5000");
  send("option name Ponder type check default false");
  send("option name UseNNUE type check default true");
  send("option name NNUEFile type string default <empty>");
  send("option name Contempt type spin default 0 min -100 max 100");
#ifndef AURORA_TUNE  // Which offers it as "optimism".
  send("option name Optimism type spin default " + std::to_string(SearchParams{}.optimism) +
       " min 0 max 150");
#endif
#ifdef AURORA_TUNE
  for (const SearchParamInfo& info : searchParamList()) {
    send(std::string("option name ") + info.name + " type spin default " +
         std::to_string(search_.params().*info.value) + " min " + std::to_string(info.min) +
         " max " + std::to_string(info.max));
  }
#endif
  warnWithoutNetwork();
  send("uciok");
}

void Uci::handleUciNewGame() {
  waitForSearch();
  position_.set_startpos();
  search_.clear();
  game_keys_.assign(1, position_.key());
}

void Uci::handlePosition(std::istringstream& iss) {
  waitForSearch();

  // "startpos", "fen <fields>", or just the FEN fields, then optionally "moves".
  std::string fen;
  std::string token;
  while (iss >> token && token != "moves") {
    if (fen.empty() && token == "fen") {
      continue;
    }
    if (!fen.empty()) fen += ' ';
    fen += token;
  }

  if (!position_.setFromFEN(fen)) {
    send("info string Ignored invalid position: " + fen);
    return;  // The previous position is still in place.
  }
  game_keys_.assign(1, position_.key());

  while (iss >> token) {
    const Move move = parseLegalMove(position_, token);
    if (move == kNullMove) {
      // Later moves were meant for a position we cannot reach.
      send("info string Illegal move " + token + "; ignored it and any after it");
      break;
    }
    position_.apply_move(move);
    game_keys_.push_back(position_.key());
  }
}

void Uci::handleGo(std::istringstream& iss) {
  const auto received = std::chrono::steady_clock::now();
  waitForSearch();

  SearchLimits limits;
  bool depth_set = false;
  bool infinite = false;
  bool ponder = false;
  int movetime = 0;
  int movestogo = 0;
  int time_left[2] = {0, 0};
  int increment[2] = {0, 0};
  bool has_clock[2] = {false, false};

  const auto read_int = [&iss](int& value) {
    // Too large a number becomes the largest one, and anything else that is not a number 0.
    long long wide = 0;
    if (!(iss >> wide)) iss.clear();
    value = static_cast<int>(std::clamp(wide, -1'000'000'000LL, 1'000'000'000LL));
  };

  std::string token;
  while (iss >> token) {
    if (token == "depth") {
      read_int(limits.max_depth);
      limits.max_depth = std::max(1, limits.max_depth);
      depth_set = true;
    } else if (token == "nodes") {
      long long nodes = 0;
      if (!(iss >> nodes)) iss.clear();
      limits.max_nodes = static_cast<std::uint64_t>(std::max(0LL, nodes));
    } else if (token == "mate") {
      read_int(limits.mate_in);
    } else if (token == "movetime") {
      read_int(movetime);
    } else if (token == "wtime") {
      read_int(time_left[0]);
      has_clock[0] = true;
    } else if (token == "btime") {
      read_int(time_left[1]);
      has_clock[1] = true;
    } else if (token == "winc") {
      read_int(increment[0]);
    } else if (token == "binc") {
      read_int(increment[1]);
    } else if (token == "movestogo") {
      read_int(movestogo);
    } else if (token == "infinite") {
      infinite = true;
    } else if (token == "ponder") {
      ponder = true;
    } else {
      // Moves after "searchmoves"; anything else is not a move and is skipped.
      const Move move = parseLegalMove(position_, token);
      if (move != kNullMove) limits.search_moves.push_back(move);
    }
  }

  const int us = static_cast<int>(position_.side_to_move());
  if (!infinite) {
    if (movetime > 0) {
      // No soft limit: use all of it, less the time for messages to the GUI.
      limits.hard_time_ms = std::max(1, movetime - move_overhead_ms_);
    } else if (has_clock[us]) {
      const TimeBudget budget = allocateTime(time_left[us], increment[us], movestogo,
                                             move_overhead_ms_, position_.fullmove_number());
      limits.soft_time_ms = budget.soft_ms;
      limits.hard_time_ms = budget.hard_ms;
    } else if (!depth_set && limits.max_nodes == 0 && limits.mate_in <= 0 && !ponder) {
      limits.max_depth = 6;  // A bare "go".
    }
  }

  limits.analysis = infinite;
  limits.game_history = &game_keys_;
  limits.on_depth = [this](const SearchInfo& info) { send(formatInfo(info)); };

  // Before the thread exists, so a "stop" or "ponderhit" sent right after this
  // command cannot be overwritten by the search starting up.
  search_.prepare(ponder, received);
  hold_best_move_ = infinite || ponder;

  search_thread_ = std::thread([this, position = position_, limits = std::move(limits)]() mutable {
    const Move best_move = search_.start(position, limits);
    const std::vector<Move> pv = search_.getPV(position);

    // In these modes the GUI decides when the search is over, even if the engine
    // has run out of things to look at.
    {
      std::unique_lock<std::mutex> lock(hold_mutex_);
      hold_changed_.wait(lock, [this] { return !hold_best_move_; });
    }

    std::string reply = "bestmove " + toUci(best_move);
    if (pv.size() > 1 && pv[0] == best_move) {
      reply += " ponder " + toUci(pv[1]);
    }
    send(reply);
  });
}

void Uci::handleSetOption(std::istringstream& iss) {
  // Options replace the hash table or the network, which a search would be using.
  waitForSearch();

  std::string token;
  std::string name;
  std::string value;
  while (iss >> token) {
    if (token == "name") {
      std::getline(iss, name);
      if (!name.empty() && name[0] == ' ') {
        name.erase(0, 1);
      }
      std::size_t value_pos = name.find(" value ");
      if (value_pos != std::string::npos) {
        value = name.substr(value_pos + 7);
        name = name.substr(0, value_pos);
      }
      break;
    }
  }

#ifdef AURORA_TUNE
  for (const SearchParamInfo& info : searchParamList()) {
    if (name == info.name) {
      SearchParams params = search_.params();
      try { params.*info.value = std::stoi(value); } catch (...) { return; }
      search_.setParams(params);
      return;
    }
  }
#endif
  if (name == "Hash") {
    int mb = 64;
    try { mb = std::stoi(value); } catch (...) {}
    if (mb < 1) mb = 1;
    if (mb > 4096) mb = 4096;
    search_.resizeTT(static_cast<std::size_t>(mb));
    send("info string Hash set to " + std::to_string(mb) + " MB");
  } else if (name == "Move Overhead") {
    try { move_overhead_ms_ = std::clamp(std::stoi(value), 0, 5000); } catch (...) {}
  } else if (name == "Threads") {
    int threads = 1;
    try { threads = std::stoi(value); } catch (...) {}
    threads = std::clamp(threads, 1, kMaxThreads);
    search_.setThreads(threads);
    send("info string Using " + std::to_string(threads) + (threads == 1 ? " thread" : " threads"));
  } else if (name == "Contempt") {
    try { search_.setContempt(std::clamp(std::stoi(value), -100, 100)); } catch (...) {}
  } else if (name == "Optimism") {
    SearchParams params = search_.params();
    try { params.optimism = std::clamp(std::stoi(value), 0, 150); } catch (...) {}
    if (params.optimism != search_.params().optimism) {
      search_.setParams(params);
      search_.clear();  // Scores found with the old value are not comparable.
    }
  } else if (name == "UseNNUE") {
    std::string lower = value;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
    const bool enable = (lower == "true" || lower == "1" || lower == "yes" || lower == "on");
    nnue::setEnabled(enable);
    search_.clear();  // Scores from the other evaluation are not comparable.
    send(std::string("info string NNUE ") + (nnue::enabled() ? "enabled" : "disabled"));
    if (enable) warnWithoutNetwork();
  } else if (name == "NNUEFile") {
    // Many GUIs send every option, including the ones left at "<empty>".
    const bool built_in = value.empty() || value == "<empty>";
    if (built_in ? nnue::loadDefault() : nnue::load(value)) {
      search_.clear();
      send("info string NNUE loaded " + (built_in ? "built-in network" : value));
    } else {
      send("info string NNUE load failed " + value + "; keeping the previous network");
    }
  }
}

void Uci::handleDebug(std::istringstream& iss) {
  std::string token;
  iss >> token;
  debug_ = (token == "on");
}

void Uci::handlePrint() {
  // Debug: print internal state
  std::cerr << "Position FEN: " << position_.toFEN() << std::endl;
  std::cerr << "Side to move: " 
            << (position_.side_to_move() == Color::White ? "White" : "Black") 
            << std::endl;
  std::cerr << "Zobrist key: " << position_.key() << std::endl;
  
  MoveList moves;
  generateLegalMoves(position_, moves);
  std::cerr << "Legal moves: " << moves.size() << std::endl;
  for (std::size_t i = 0; i < moves.size() && i < 10; ++i) {
    std::cerr << "  " << toUci(moves[i]) << std::endl;
  }
  if (moves.size() > 10) {
    std::cerr << "  ..." << std::endl;
  }
}

}  // namespace aurora
