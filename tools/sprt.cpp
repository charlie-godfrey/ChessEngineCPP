// Plays two UCI engines against each other until it is clear whether the first is
// stronger (a sequential probability ratio test), or --games have been played.
// Every opening is played twice with colours swapped, and the pair is what counts:
// its two results are not independent.
#include "movegen.h"
#include "position.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace aurora;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
  std::string a, b, book;
  int games = 8000, threads = 4, base_ms = 2000, inc_ms = 20, hash = 16;
  int report = 50;  // Pairs between progress lines.
  int moves_per_period = 0;  // 0: the base time is for the whole game.
  unsigned seed = 1;
  double elo0 = 0.0, elo1 = 10.0;  // The two strengths to tell apart.
  double bound = std::log(0.95 / 0.05);
};

double millisSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

class Engine {
 public:
  explicit Engine(const std::string& path) {
    int to[2], from[2];
    if (pipe2(to, O_CLOEXEC) || pipe2(from, O_CLOEXEC)) std::abort();
    pid_ = fork();
    if (pid_ == 0) {
      dup2(to[0], 0);
      dup2(from[1], 1);
      execl(path.c_str(), path.c_str(), static_cast<char*>(nullptr));
      _exit(1);
    }
    close(to[0]);
    close(from[1]);
    in_ = to[1];
    out_ = from[0];
  }
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  ~Engine() {
    close(in_);
    close(out_);
    kill(pid_, SIGKILL);
    waitpid(pid_, nullptr, 0);
  }

  void send(const std::string& text) {
    const std::string line = text + "\n";
    if (write(in_, line.data(), line.size()) < 0) alive_ = false;
  }

  // Reads up to the line starting with `prefix`, noting any scores on the way.
  bool waitFor(const std::string& prefix, std::string& line, double timeout_ms) {
    const auto start = Clock::now();
    while (alive_) {
      const auto end = buffer_.find('\n');
      if (end != std::string::npos) {
        line = buffer_.substr(0, end);
        buffer_.erase(0, end + 1);
        if (line.rfind(prefix, 0) == 0) return true;
        readScore(line);
        continue;
      }
      const int left = static_cast<int>(timeout_ms - millisSince(start));
      pollfd waiting{out_, POLLIN, 0};
      if (left <= 0 || poll(&waiting, 1, left) <= 0) return false;
      char chunk[4096];
      const ssize_t got = read(out_, chunk, sizeof chunk);
      if (got <= 0) alive_ = false;
      else buffer_.append(chunk, static_cast<std::size_t>(got));
    }
    return false;
  }

  bool alive() const { return alive_; }

  int score = 0;  // The last one reported, for the engine's own side.
  int index = 0;  // 0 for the new engine, 1 for the old.

 private:
  void readScore(const std::string& line) {
    const auto at = line.find(" score ");
    if (at == std::string::npos) return;
    std::istringstream words(line.substr(at + 7));
    std::string kind;
    int value = 0;
    words >> kind >> value;
    score = kind == "mate" ? (value > 0 ? 30000 : -30000) : value;
  }

  pid_t pid_ = -1;
  int in_ = -1, out_ = -1;
  bool alive_ = true;
  std::string buffer_;
};

bool ready(Engine& engine, int hash) {
  std::string line;
  engine.send("uci");
  if (!engine.waitFor("uciok", line, 20000)) return false;
  engine.send("setoption name Hash value " + std::to_string(hash));
  return true;
}

// How each engine spends its clock, by tens of its own moves in the game.
struct ClockUse {
  static constexpr int kSpans = 10;
  std::mutex mutex;
  double used[2][kSpans] = {}, left[2][kSpans] = {};
  int moves[2][kSpans] = {};
  double longest[2] = {}, lowest[2] = {1e9, 1e9};

  void add(int engine, int move, double ms, double clock) {
    std::lock_guard<std::mutex> lock(mutex);
    const int span = std::min(move / 10, kSpans - 1);
    used[engine][span] += ms;
    left[engine][span] += clock;
    ++moves[engine][span];
    longest[engine] = std::max(longest[engine], ms);
    lowest[engine] = std::min(lowest[engine], clock);
  }
} clock_use;

const std::string kNotStarted = "engine failed to start";
const char* const kCrashed = " crashed";
const char* const kStuck = " stopped answering";

// White's result: 1, 0 or -1.
int playGame(Engine& white, Engine& black, const std::string& opening, const Options& options,
             std::string& reason) {
  std::string line;
  for (Engine* engine : {&white, &black}) {
    engine->send("ucinewgame");
    engine->send("isready");
    if (!engine->waitFor("readyok", line, 20000)) {
      reason = kNotStarted;
      return engine == &white ? -1 : 1;
    }
  }
  Position position;
  position.set_startpos();
  std::vector<ZobristKey> keys{position.key()};
  std::string moves;
  const auto play = [&](const std::string& text) {
    MoveList legal;
    generateLegalMoves(position, legal);
    for (std::size_t i = 0; i < legal.size(); ++i) {
      if (toUci(legal[i]) != text) continue;
      position.apply_move(legal[i]);
      keys.push_back(position.key());
      moves += " " + text;
      return true;
    }
    return false;
  };
  std::istringstream words(opening);
  for (std::string word; words >> word;) play(word);

  double clock[2] = {double(options.base_ms), double(options.base_ms)};
  int won = 0;    // Plies in a row that the mover's score agreed on a winner.
  int level = 0;  // The same for a dead draw.
  for (int ply = 0; ply < 500; ++ply) {
    const bool white_moves = position.side_to_move() == Color::White;
    const int lost = white_moves ? -1 : 1;
    MoveList legal;
    generateLegalMoves(position, legal);
    if (legal.empty()) {
      const bool mate = position.inCheck(position.side_to_move());
      reason = mate ? "mate" : "stalemate";
      return mate ? lost : 0;
    }
    if (position.halfmove_clock() >= 100 || position.hasInsufficientMaterial() ||
        std::count(keys.begin(), keys.end(), position.key()) >= 3) {
      reason = "drawn by rule";
      return 0;
    }
    Engine& engine = white_moves ? white : black;
    double& left = clock[white_moves ? 0 : 1];
    engine.send("position startpos moves" + moves);
    const std::string inc = std::to_string(options.inc_ms);
    engine.send("go wtime " + std::to_string(int(clock[0])) + " btime " +
                std::to_string(int(clock[1])) + " winc " + inc + " binc " + inc +
                (options.moves_per_period > 0
                     ? " movestogo " + std::to_string(options.moves_per_period -
                                                      ply / 2 % options.moves_per_period)
                     : ""));
    const auto start = Clock::now();
    // Long enough that an engine held up by a busy computer is late, not counted as stuck.
    const bool answered = engine.waitFor("bestmove", line, left + 10000);
    const double spent = millisSince(start);
    left -= spent;
    if (answered) clock_use.add(engine.index, ply / 2, spent, left);
    if (!answered || left < 0) {
      reason = std::string(engine.index == 0 ? "new" : "old") +
               (answered ? " lost on time" : engine.alive() ? kStuck : kCrashed);
      return lost;
    }
    left += options.inc_ms;
    if (options.moves_per_period > 0 && (ply / 2 + 1) % options.moves_per_period == 0) {
      left += options.base_ms;
    }
    std::istringstream reply(line);
    std::string word, move;
    reply >> word >> move;
    if (!play(move)) {
      reason = "illegal move " + move;
      return lost;
    }
    const int score = white_moves ? engine.score : -engine.score;
    won = score > 1000 ? std::max(1, won + 1) : score < -1000 ? std::min(-1, won - 1) : 0;
    level = ply >= 60 && std::abs(score) <= 8 ? level + 1 : 0;
    if (std::abs(won) >= 8 || level >= 12) {
      reason = level >= 12 ? "agreed draw" : "agreed win";
      return level >= 12 ? 0 : won > 0 ? 1 : -1;
    }
  }
  reason = "too long";
  return 0;
}

double expected(double elo) { return 1.0 / (1.0 + std::pow(10.0, -elo / 400.0)); }
double toElo(double score) {
  score = std::clamp(score, 0.001, 0.999);
  return -400.0 * std::log10(1.0 / score - 1.0);
}

struct Tally {
  std::array<int, 5> pairs{};  // By points scored in the pair, in halves: 0 to 4.

  int count() const { return pairs[0] + pairs[1] + pairs[2] + pairs[3] + pairs[4]; }
  double mean() const {
    double total = 0;
    for (int i = 0; i < 5; ++i) total += pairs[i] * i / 4.0;
    return total / count();
  }
  double variance() const {
    const double m = mean();
    double total = 0;
    for (int i = 0; i < 5; ++i) total += pairs[i] * (i / 4.0 - m) * (i / 4.0 - m);
    return total / count();
  }
  // Log of how much better elo1 explains the results than elo0 (normal approximation).
  double ratio(double elo0, double elo1) const {
    if (count() < 100 || variance() == 0.0) return 0.0;
    const double s0 = expected(elo0), s1 = expected(elo1);
    return count() * (s1 - s0) * (2 * mean() - s0 - s1) / (2 * variance());
  }
};

bool parse(int argc, char** argv, Options& o) {
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string name = argv[i], value = argv[i + 1];
    if (name == "--a") o.a = value;
    else if (name == "--b") o.b = value;
    else if (name == "--book") o.book = value;
    else if (name == "--games") o.games = std::atoi(value.c_str());
    else if (name == "--threads") o.threads = std::atoi(value.c_str());
    else if (name == "--base") o.base_ms = std::atoi(value.c_str());
    else if (name == "--inc") o.inc_ms = std::atoi(value.c_str());
    else if (name == "--moves") o.moves_per_period = std::atoi(value.c_str());
    else if (name == "--hash") o.hash = std::atoi(value.c_str());
    else if (name == "--report") o.report = std::max(1, std::atoi(value.c_str()));
    else if (name == "--seed") o.seed = static_cast<unsigned>(std::atoi(value.c_str()));
    else if (name == "--elo0") o.elo0 = std::atof(value.c_str());
    else if (name == "--elo1") o.elo1 = std::atof(value.c_str());
    else return false;
  }
  return argc % 2 == 1 && !o.a.empty() && !o.b.empty() && !o.book.empty() && o.games > 0 &&
         o.threads > 0 && o.elo1 > o.elo0;
}

}  // namespace

int main(int argc, char** argv) {
  signal(SIGPIPE, SIG_IGN);
  Options options;
  if (!parse(argc, argv, options)) {
    std::cerr << "Usage: sprt --a new --b old --book openings.uci [--games 8000] [--threads 4]\n"
                 "            [--base 2000] [--inc 20] [--moves 0] [--hash 16] [--elo0 0] [--elo1 10] [--seed 1]\n"
                 "            [--report 50]\n";
    return 2;
  }
  std::vector<std::string> book;
  std::ifstream in(options.book);
  for (std::string line; std::getline(in, line);) {
    if (!line.empty()) book.push_back(line);
  }
  if (book.empty()) {
    std::cerr << "No openings in " << options.book << "\n";
    return 2;
  }
  std::shuffle(book.begin(), book.end(), std::mt19937_64(options.seed));

  std::mutex mutex;
  Tally tally;
  std::map<std::string, int> reasons;
  std::size_t next = 0;
  bool stop = false, failed = false;
  const auto report = [&] {
    const double error = 1.96 * std::sqrt(tally.variance() / tally.count());
    std::cout << std::fixed << std::setprecision(1) << 2 * tally.count() << " games: elo "
              << toElo(tally.mean()) << " [" << toElo(tally.mean() - error) << ", "
              << toElo(tally.mean() + error) << "]  llr " << std::setprecision(2)
              << tally.ratio(options.elo0, options.elo1) << " of +-" << options.bound << "  pairs";
    for (int n : tally.pairs) std::cout << " " << n;
    std::cout << "  lost on time " << reasons["new lost on time"] << " new, "
              << reasons["old lost on time"] << " old";
    for (const char* name : {"new", "old"}) {
      for (const char* fault : {kCrashed, kStuck}) {
        const auto found = reasons.find(std::string(name) + fault);
        if (found != reasons.end()) std::cout << "  " << found->first << " " << found->second;
      }
    }
    std::cout << std::endl;
  };
  const auto work = [&] {
    while (true) {
      std::string opening;
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (stop || next >= static_cast<std::size_t>(options.games / 2)) return;
        opening = book[next++ % book.size()];
      }
      // An overloaded computer can fail to start an engine: wait and try that game again.
      // A game that did start always counts, also when an engine crashes in it.
      std::unique_ptr<Engine> a, b;
      std::string reason[2];
      int points = 2;
      for (int game = 0; game < 2; ++game) {
        for (int attempt = 1;; ++attempt) {
          if (!a) {
            a = std::make_unique<Engine>(options.a);
            b = std::make_unique<Engine>(options.b);
            b->index = 1;
          }
          reason[game] = kNotStarted;
          int result = 0;
          if (ready(*a, options.hash) && ready(*b, options.hash)) {
            result = game == 0 ? playGame(*a, *b, opening, options, reason[game])
                               : -playGame(*b, *a, opening, options, reason[game]);
          }
          const bool started = reason[game] != kNotStarted;
          const bool broken = reason[game].find(kCrashed) != std::string::npos ||
                              reason[game].find(kStuck) != std::string::npos;
          if (!started || broken) {
            a.reset();
            b.reset();
          }
          if (started) {
            points += result;
            break;
          }
          {
            std::lock_guard<std::mutex> lock(mutex);
            std::cerr << "An engine did not start (attempt " << attempt << ")" << std::endl;
            if (attempt == 5) failed = stop = true;
            if (stop) return;
          }
          std::this_thread::sleep_for(std::chrono::seconds(5));
        }
      }
      std::lock_guard<std::mutex> lock(mutex);
      // Pairs still being played when the test ends are left out.
      if (stop) return;
      ++tally.pairs[points];
      ++reasons[reason[0]];
      ++reasons[reason[1]];
      if (tally.count() % options.report == 0) report();
      stop = std::abs(tally.ratio(options.elo0, options.elo1)) >= options.bound;
    }
  };
  std::vector<std::thread> workers;
  for (int i = 0; i < options.threads; ++i) workers.emplace_back(work);
  for (std::thread& worker : workers) worker.join();

  if (tally.count() == 0) return 2;
  report();
  for (const auto& [reason, count] : reasons) std::cout << "  " << reason << ": " << count << "\n";
  std::cout << "clock use, ms per move (ms left) for moves 1-10, 11-20, ...\n" << std::setprecision(0);
  for (int e = 0; e < 2; ++e) {
    std::cout << (e == 0 ? "  new:" : "  old:");
    for (int i = 0; i < ClockUse::kSpans; ++i) {
      const int n = clock_use.moves[e][i];
      if (n > 0) std::cout << " " << clock_use.used[e][i] / n << " (" << clock_use.left[e][i] / n << ")";
    }
    std::cout << "  longest " << clock_use.longest[e] << ", lowest clock " << clock_use.lowest[e] << "\n";
  }
  const double ratio = tally.ratio(options.elo0, options.elo1);
  std::cout << (ratio >= options.bound ? "PASS" : ratio <= -options.bound ? "FAIL" : "UNDECIDED")
            << std::endl;
  return failed ? 2 : 0;
}
