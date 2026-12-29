#include "uci.h"
#include "check.h"

#include <chrono>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

// Collects the engine's output; safe to read while the search thread writes.
class LockedBuffer : public std::stringbuf {
 public:
  std::string take() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    std::string text = str();
    str("");
    return text;
  }
  bool has(const std::string& part) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return str().find(part) != std::string::npos;
  }

 protected:
  std::streamsize xsputn(const char* text, std::streamsize count) override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return std::stringbuf::xsputn(text, count);
  }
  int_type overflow(int_type c) override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return std::stringbuf::overflow(c);
  }

 private:
  std::recursive_mutex mutex_;  // xsputn may call overflow.
};

// Drives the engine the way a GUI would.
struct Session {
  std::istringstream in;
  LockedBuffer buffer;
  std::ostream out{&buffer};
  aurora::Uci uci{in, out};

  void send(const std::string& line) { uci.handleCommand(line); }

  std::string stopAndRead() {
    send("stop");
    return buffer.take();
  }
};

bool contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

int count(const std::string& text, const std::string& part) {
  int n = 0;
  for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) ++n;
  return n;
}

std::string bestMove(const std::string& text) {
  const std::size_t at = text.find("bestmove ");
  CHECK(at != std::string::npos);
  std::istringstream rest(text.substr(at + 9));
  std::string move;
  rest >> move;
  return move;
}

void sleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

int msSince(Clock::time_point start) {
  return static_cast<int>(
      std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count());
}

void test_immediate_stop_is_not_lost() {
  Session session;
  const auto start = Clock::now();
  for (int i = 0; i < 50; ++i) {
    session.send("go infinite");
    CHECK(count(session.stopAndRead(), "bestmove ") == 1);
  }
  CHECK(msSince(start) < 10000);
  std::cout << "[OK] Immediate stop ends an infinite search\n";
}

void test_isready_does_not_stop_the_search() {
  Session session;
  session.send("go infinite");
  session.send("isready");
  sleepMs(100);
  session.send("isready");
  const std::string text = session.stopAndRead();
  CHECK(count(text, "readyok") == 2);
  CHECK(text.rfind("readyok") < text.find("bestmove"));
  std::cout << "[OK] isready is answered during a search\n";
}

void test_infinite_waits_for_stop() {
  // Mate in one: the search itself finishes almost at once.
  Session session;
  session.send("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1");
  session.send("go infinite");
  sleepMs(300);
  session.send("isready");
  const std::string text = session.stopAndRead();
  CHECK(text.find("readyok") < text.find("bestmove"));
  CHECK(bestMove(text) == "a1a8");
  CHECK(contains(text, "score mate 1 "));
  std::cout << "[OK] Infinite search holds bestmove until stop\n";
}

void test_ponder() {
  Session session;
  session.send("go ponder wtime 600 btime 600");
  sleepMs(300);  // Longer than the engine would think on this clock.
  session.send("isready");
  session.send("ponderhit");
  sleepMs(1000);
  const std::string text = session.stopAndRead();
  CHECK(text.find("readyok") < text.find("bestmove"));
  CHECK(count(text, "bestmove ") == 1);
  std::cout << "[OK] Pondering starts the clock at ponderhit\n";
}

void test_go_limits() {
  Session session;
  session.send("go nodes 50000");
  sleepMs(1500);
  std::string text = session.stopAndRead();
  CHECK(contains(text, "info depth 7 "));  // The old fallback stopped at 6.
  CHECK(count(text, "bestmove ") == 1);

  session.send("position startpos");
  session.send("go depth 3 searchmoves a2a3 h2h3");
  sleepMs(300);
  const std::string move = bestMove(session.stopAndRead());
  CHECK(move == "a2a3" || move == "h2h3");

  session.send("position fen kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1");
  session.send("go mate 2");
  sleepMs(1000);
  text = session.stopAndRead();
  CHECK(contains(text, "score mate 2 "));
  CHECK(bestMove(text) == "a1a6");
  std::cout << "[OK] go nodes, searchmoves and mate\n";
}

void test_low_clock() {
  // Each move must leave time for the GUI, however little is left. Not timed with sleepMs, as
  // Windows may sleep for 16 ms instead of 1.
  Session session;
  session.send("setoption name Move Overhead value 20");
  for (int left : {15, 25, 40, 100}) {
    [[maybe_unused]] const auto start = Clock::now();
    session.send("go wtime " + std::to_string(left) + " btime 1000 winc 10");
    while (!session.buffer.has("bestmove")) std::this_thread::yield();
    // Checked builds run many times slower, so only optimised ones are timed.
#if defined(NDEBUG) && !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
    CHECK(msSince(start) < left);
#endif
    session.stopAndRead();
  }
  // A fixed time per move must leave the same reserve.
  for (int movetime : {30, 60}) {
    [[maybe_unused]] const auto start = Clock::now();
    session.send("go movetime " + std::to_string(movetime));
    while (!session.buffer.has("bestmove")) std::this_thread::yield();
#if defined(NDEBUG) && !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
    CHECK(msSince(start) < movetime);
#endif
    session.stopAndRead();
  }
  std::cout << "[OK] Moves in time with a low clock\n";
}

void test_info_lines() {
  Session session;
  session.send("go depth 5");
  sleepMs(500);
  const std::string text = session.stopAndRead();
  CHECK(count(text, "info depth ") == 5);
  for (const char* field : {" score cp ", " nodes ", " nps ", " time ", " pv "}) {
    CHECK(count(text, field) == 5);
  }
  std::cout << "[OK] One info line per iteration\n";
}

void test_bad_positions() {
  Session session;
  // The last good position stays in place: white to move has 20 legal moves.
  for (const char* fen : {"8/8/8/8/8/8/8/8 w - - 0 1",
                          "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
                          "nonsense"}) {
    session.send(std::string("position fen ") + fen);
    session.send("go depth 1 searchmoves e2e4");
    CHECK(bestMove(session.stopAndRead()) == "e2e4");
  }

  // e7e6 is applied to the position after e2e4 only if the illegal move is not
  // skipped over: here everything from it on must be ignored.
  session.send("position startpos moves e2e4 e2e4 e7e5");
  session.send("go depth 1 searchmoves e7e5");
  const std::string text = session.stopAndRead();
  CHECK(contains(text, "Illegal move e2e4"));
  CHECK(bestMove(text) == "e7e5");

  // No legal moves at all.
  session.send("position fen 8/8/8/8/8/3k4/3p4/3K4 w - - 0 1");
  session.send("go depth 3");
  CHECK(bestMove(session.stopAndRead()) == "0000");

  // Lines may end the Windows way, and a clock may be too large for 32 bits.
  session.send("setoption name UseNNUE value true \r");
  session.send("position startpos\r");
  session.send("go wtime 3000000000 btime 3000000000\r");
  sleepMs(300);
  const std::string running = session.buffer.take();
  CHECK(contains(running, "NNUE enabled"));
  CHECK(!contains(running, "bestmove"));
  CHECK(contains(session.stopAndRead(), "bestmove"));
  std::cout << "[OK] Bad positions and moves are contained\n";
}

void test_options_during_search() {
  Session session;
  session.send("go infinite");
  sleepMs(50);
  session.send("setoption name Hash value 1");
  session.send("go infinite");
  sleepMs(50);
  session.send("setoption name NNUEFile value /does/not/exist");
  const std::string text = session.stopAndRead();
  CHECK(text.find("bestmove") < text.find("Hash set to 1 MB"));
  CHECK(contains(text, "NNUE load failed"));
  std::cout << "[OK] setoption waits for the search to end\n";
}

void test_threads() {
  Session session;
  session.send("setoption name Threads value 4");
  session.send("position fen kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1");
  session.send("go mate 2");
  sleepMs(1000);
  CHECK(bestMove(session.stopAndRead()) == "a1a6");

  session.send("position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
  for (int i = 0; i < 20; ++i) {
    session.send("go infinite");
    if (i % 2) sleepMs(10);
    CHECK(count(session.stopAndRead(), "bestmove ") == 1);
  }
  session.send("setoption name Hash value 1");  // Small enough to fight over.
  session.send("go movetime 500");
  session.send("isready");
  sleepMs(700);
  session.send("setoption name Threads value 1");
  session.send("go depth 5");
  sleepMs(300);
  CHECK(count(session.stopAndRead(), "bestmove ") == 2);
  std::cout << "[OK] Several threads\n";
}

void test_nnue_options() {
  Session session;
  const auto depthOneScore = [&] {
    session.send("ucinewgame");
    session.send("position fen r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10");
    session.send("go depth 1");
    while (!session.buffer.has("bestmove")) sleepMs(1);
    const std::string text = session.stopAndRead();
    return text.substr(text.find(" score "), text.find(" nodes ") - text.find(" score "));
  };
  const std::string network = depthOneScore();
  session.send("setoption name UseNNUE value false");
  const std::string classic = depthOneScore();
  CHECK(classic != network);

  // A GUI sending the default back must not switch NNUE on or lose the network.
  session.send("setoption name NNUEFile value <empty>");
  CHECK(contains(session.stopAndRead(), "NNUE loaded built-in network"));
  CHECK(depthOneScore() == classic);
  session.send("setoption name UseNNUE value true");
  CHECK(depthOneScore() == network);
  std::cout << "[OK] NNUE options\n";
}

void test_style_options() {
  Session session;
  const auto scoreAt = [&](const std::string& fen, const std::string& go) {
    session.send("position fen " + fen);
    session.send(go);
    if (go == "go infinite") sleepMs(150);
    else while (!session.buffer.has("bestmove")) sleepMs(1);
    const std::string text = session.stopAndRead();
    const std::size_t at = text.rfind(" score cp ");
    CHECK(at != std::string::npos);
    return std::stoi(text.substr(at + 10));
  };
  const std::string draw = "7k/8/8/8/8/8/1p6/K7 w - - 0 1";
  const std::string ahead = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  CHECK(scoreAt(draw, "go depth 4") == 0);
  const int usual = scoreAt(ahead, "go depth 4");
  session.send("setoption name Contempt value 40");
  CHECK(scoreAt(draw, "go depth 4") == -40);
  CHECK(scoreAt(draw, "go infinite") == 0);  // Analysis leaves it out.
  session.send("setoption name Threads value 2");
  CHECK(scoreAt(draw, "go depth 4") == -40);  // A helper made later has it too.
  session.send("setoption name Threads value 1");
  session.send("setoption name Contempt value 0");
  CHECK(scoreAt(draw, "go depth 4") == 0);
  session.send("setoption name Optimism value 150");
  CHECK(scoreAt(ahead, "go depth 4") > usual + 50);
  std::cout << "[OK] Contempt and optimism options\n";
}

}  // namespace

int main() {
  test_immediate_stop_is_not_lost();
  test_isready_does_not_stop_the_search();
  test_infinite_waits_for_stop();
  test_ponder();
  test_go_limits();
  test_low_clock();
  test_info_lines();
  test_bad_positions();
  test_options_during_search();
  test_threads();
  test_nnue_options();
  test_style_options();
  std::cout << "\nAll UCI tests passed!\n";
  return 0;
}
