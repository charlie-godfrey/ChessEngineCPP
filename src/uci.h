#pragma once

#include "position.h"
#include "search.h"

#include <condition_variable>
#include <iosfwd>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace aurora {

class Uci {
 public:
  Uci();
  Uci(std::istream& in, std::ostream& out);
  ~Uci();
  void run();

  // Runs one command. Returns true for "quit".
  bool handleCommand(const std::string& line);

 private:
  void handleUci();
  void handleUciNewGame();
  void handlePosition(std::istringstream& iss);
  void handleGo(std::istringstream& iss);
  void handleSetOption(std::istringstream& iss);
  void handleDebug(std::istringstream& iss);
  void handlePrint();

  void warnWithoutNetwork();

  // Writes one whole line. Both threads must go through this.
  void send(const std::string& line);
  void releaseBestMove();
  // Stops any running search and waits for its "bestmove".
  void waitForSearch();

  std::istream& in_;
  std::ostream& out_;
  std::mutex output_mutex_;

  Position position_;
  Search search_;
  bool debug_ = false;
  int move_overhead_ms_ = 10;  // Kept in reserve on every move.
  std::vector<ZobristKey> game_keys_;

  std::thread search_thread_;
  // While set, a finished search holds back its "bestmove".
  bool hold_best_move_ = false;
  std::mutex hold_mutex_;
  std::condition_variable hold_changed_;
};

}  // namespace aurora
