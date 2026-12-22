// Tunes the search parameters by self-play with SPSA: every game pair moves all
// parameters a little in a random direction for one side and the opposite way for the
// other, and the result nudges them towards the winner.
//
// Games use a fixed number of nodes per move, so other programs running on the
// machine do not disturb the result. They start from a book of openings (--book,
// one line of UCI moves per opening) or else from eight random moves. --only picks
// the parameters to tune; the rest keep their starting values. The values saved
// at the end are the average over the last part of the run (--average), which
// smooths out the random wandering of the final steps. An interrupted run continues
// with --skip, the number of pairs it had finished, and --params, its output.
#include "evaluate.h"
#include "movegen.h"
#include "nnue.h"
#include "params.h"
#include "position.h"
#include "search.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace aurora;

namespace {

struct Options {
  int pairs = 10000;
  std::uint64_t nodes = 8000;
  int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  std::uint32_t seed = 1;
  double rate = 0.5;  // First moves, in tenths of a parameter step per game won by.
  int skip = 0;  // Pairs already played by an interrupted run; give its --out as --params.
  std::string params;  // Starting point; the built-in values if empty.
  std::string out = "spsa_params.json";
  std::string book;     // Openings, one line of UCI moves each.
  std::string only;     // Comma-separated names of the parameters to tune.
  double average = 0.25;  // Fraction of the run, at its end, whose values are averaged.
};

// The openings of a book, as lists of moves. Lines that are not legal are skipped.
std::vector<std::vector<Move>> loadBook(const std::string& path) {
  std::vector<std::vector<Move>> book;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream words(line);
    std::string word;
    Position position;
    position.set_startpos();
    std::vector<Move> opening;
    bool legal = true;
    while (legal && words >> word) {
      MoveList moves;
      generateLegalMoves(position, moves);
      legal = false;
      for (std::size_t i = 0; i < moves.size(); ++i) {
        if (toUci(moves[i]) == word) {
          opening.push_back(moves[i]);
          position.apply_move(moves[i]);
          legal = true;
          break;
        }
      }
    }
    if (legal && !opening.empty()) book.push_back(std::move(opening));
  }
  return book;
}

Position bookOpening(const std::vector<Move>& opening, std::vector<ZobristKey>& keys) {
  Position position;
  position.set_startpos();
  keys.assign(1, position.key());
  for (Move move : opening) {
    position.apply_move(move);
    keys.push_back(position.key());
  }
  return position;
}

// A position after eight random moves that is still roughly level.
Position randomOpening(std::mt19937_64& rng, std::vector<ZobristKey>& keys) {
  while (true) {
    Position position;
    position.set_startpos();
    keys.assign(1, position.key());
    for (int ply = 0; ply < 8; ++ply) {
      MoveList moves;
      generateLegalMoves(position, moves);
      if (moves.empty()) break;
      position.apply_move(moves[rng() % moves.size()]);
      keys.push_back(position.key());
    }
    MoveList moves;
    generateLegalMoves(position, moves);
    if (!moves.empty() && std::abs(evaluate(position)) < 100) return position;
  }
}

// 1 if White wins, -1 if Black does, 0 for a draw.
int playGame(Position position, std::vector<ZobristKey> keys, Search& white, Search& black,
             std::uint64_t nodes) {
  white.clear();
  black.clear();
  int decided = 0;  // Plies in a row that both sides agreed on a clear winner.
  for (int ply = 0; ply < 400; ++ply) {
    const bool white_moves = position.side_to_move() == Color::White;
    MoveList moves;
    generateLegalMoves(position, moves);
    if (moves.empty()) {
      if (!position.inCheck(position.side_to_move())) return 0;
      return white_moves ? -1 : 1;
    }
    if (position.halfmove_clock() >= 100 || position.hasInsufficientMaterial() ||
        std::count(keys.begin(), keys.end(), position.key()) >= 3) {
      return 0;
    }

    Search& search = white_moves ? white : black;
    SearchLimits limits;
    limits.max_nodes = nodes;
    limits.game_history = &keys;
    const Move move = search.start(position, limits);
    const int score = white_moves ? search.getScore(position) : -search.getScore(position);
    decided = score > 1000 ? std::max(1, decided + 1) : score < -1000 ? std::min(-1, decided - 1) : 0;
    if (std::abs(decided) >= 6) return decided > 0 ? 1 : -1;

    position.apply_move(move);
    keys.push_back(position.key());
  }
  return 0;
}

bool parse(int argc, char** argv, Options& options) {
  for (int i = 1; i < argc; i += 2) {
    const std::string arg = argv[i];
    if (i + 1 >= argc) return false;
    const char* value = argv[i + 1];
    if (arg == "--pairs") options.pairs = std::atoi(value);
    else if (arg == "--nodes") options.nodes = std::strtoull(value, nullptr, 10);
    else if (arg == "--threads") options.threads = std::atoi(value);
    else if (arg == "--seed") options.seed = static_cast<std::uint32_t>(std::atoi(value));
    else if (arg == "--rate") options.rate = std::atof(value);
    else if (arg == "--params") options.params = value;
    else if (arg == "--out") options.out = value;
    else if (arg == "--book") options.book = value;
    else if (arg == "--only") options.only = value;
    else if (arg == "--skip") options.skip = std::atoi(value);
    else if (arg == "--average") options.average = std::atof(value);
    else return false;
  }
  return options.skip >= 0 && options.skip < options.pairs && options.nodes > 0 && options.threads > 0 &&
         options.average >= 0.0 && options.average <= 1.0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse(argc, argv, options)) {
    std::cerr << "Usage: spsa [--pairs 10000] [--nodes 8000] [--threads N] [--rate 0.5]\n"
                 "            [--params start.json] [--out spsa_params.json] [--seed N]\n"
                 "            [--book openings.uci] [--only name,name,...] [--average 0.25] [--skip 0]\n";
    return 1;
  }
  EngineParams start;
  if (!options.params.empty()) {
    std::ifstream in(options.params);
    std::stringstream text;
    text << in.rdbuf();
    if (!in || !parseEngineParamsJson(text.str(), start)) {
      std::cerr << "Cannot read " << options.params << "\n";
      return 1;
    }
  }
  if (!nnue::loadDefault()) return 1;
  nnue::setEnabled(true);

  std::vector<std::vector<Move>> book;
  if (!options.book.empty()) {
    book = loadBook(options.book);
    if (book.empty()) {
      std::cerr << "No openings in " << options.book << "\n";
      return 1;
    }
    std::cout << book.size() << " openings from " << options.book << std::endl;
  }

  std::vector<SearchParamInfo> tuned;
  std::vector<double> value;
  const std::string only = "," + options.only + ",";
  for (const SearchParamInfo& info : searchParamList()) {
    if (info.step == 0) continue;
    if (!options.only.empty() && only.find("," + std::string(info.name) + ",") == std::string::npos) continue;
    tuned.push_back(info);
    value.push_back(start.search.*info.value);
  }
  if (tuned.empty()) {
    std::cerr << "No parameters to tune\n";
    return 1;
  }
  std::cout << "Tuning";
  for (const SearchParamInfo& info : tuned) std::cout << " " << info.name;
  std::cout << std::endl;
  // Sums of the values after each pair of the last part of the run.
  const int average_from = options.pairs - static_cast<int>(options.average * options.pairs);
  std::vector<double> sum(tuned.size(), 0.0);
  int summed = 0;

  std::mutex mutex;
  int started = options.skip;
  int finished = options.skip;
  int draws = 0;

  // The usual SPSA schedules: perturbations shrink slowly, steps faster.
  const auto perturbation = [&](int k) {
    return std::pow((k + 1.0) / options.pairs, -0.101);
  };
  const auto gain = [&](int k) {
    const double offset = 0.1 * options.pairs;
    return options.rate * 0.1 * std::pow((k + 1.0 + offset) / (1.0 + offset), -0.602);
  };
  const auto current = [&] {
    EngineParams params = start;
    for (std::size_t i = 0; i < tuned.size(); ++i) {
      params.search.*tuned[i].value = static_cast<int>(std::lround(value[i]));
    }
    return params;
  };
  const auto averaged = [&] {
    EngineParams params = current();
    if (summed == 0) return params;
    for (std::size_t i = 0; i < tuned.size(); ++i) {
      params.search.*tuned[i].value = static_cast<int>(std::lround(sum[i] / summed));
    }
    return params;
  };

  const auto work = [&] {
    Search plus, minus;
    plus.resizeTT(4);
    minus.resizeTT(4);
    std::vector<double> direction(tuned.size());
    while (true) {
      int k;
      SearchParams plus_params = start.search, minus_params = start.search;
      std::mt19937_64 rng;
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (started >= options.pairs) return;
        k = started++;
        rng.seed(options.seed * 1000003ULL + static_cast<std::uint64_t>(k));
        for (std::size_t i = 0; i < tuned.size(); ++i) {
          direction[i] = rng() & 1 ? 1.0 : -1.0;
          const double shift = direction[i] * perturbation(k) * tuned[i].step;
          // Rounding at random keeps small shifts of small integers meaningful.
          const auto rounded = [&](double x) {
            const double fraction = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            return std::clamp(static_cast<int>(std::floor(x + fraction)), tuned[i].min,
                              tuned[i].max);
          };
          plus_params.*tuned[i].value = rounded(value[i] + shift);
          minus_params.*tuned[i].value = rounded(value[i] - shift);
        }
      }
      plus.setParams(plus_params);
      minus.setParams(minus_params);

      std::vector<ZobristKey> keys;
      const Position opening =
          book.empty() ? randomOpening(rng, keys) : bookOpening(book[rng() % book.size()], keys);
      const int result = playGame(opening, keys, plus, minus, options.nodes) -
                         playGame(opening, keys, minus, plus, options.nodes);

      std::lock_guard<std::mutex> lock(mutex);
      for (std::size_t i = 0; i < tuned.size(); ++i) {
        value[i] = std::clamp(value[i] + gain(k) * result * direction[i] * tuned[i].step,
                              static_cast<double>(tuned[i].min), static_cast<double>(tuned[i].max));
      }
      draws += result == 0;
      ++finished;
      if (finished > average_from) {
        for (std::size_t i = 0; i < tuned.size(); ++i) sum[i] += value[i];
        ++summed;
      }
      if (finished % std::max(1, options.pairs / 40) == 0 || finished == options.pairs) {
        std::cout << finished << " pairs (" << 100 * draws / (finished - options.skip) << "% level):";
        for (std::size_t i = 0; i < tuned.size(); ++i) {
          std::cout << " " << tuned[i].name << "=" << std::lround(value[i]);
        }
        std::cout << std::endl;
        std::ofstream(options.out) << engineParamsToJson(current()) << "\n";
      }
    }
  };
  std::vector<std::thread> workers;
  for (int i = 0; i < options.threads; ++i) workers.emplace_back(work);
  for (std::thread& worker : workers) worker.join();
  const EngineParams result = averaged();
  std::ofstream(options.out) << engineParamsToJson(result) << "\n";
  std::cout << "Average of the last " << summed << " pairs:";
  for (std::size_t i = 0; i < tuned.size(); ++i) {
    std::cout << " " << tuned[i].name << "=" << result.search.*tuned[i].value;
  }
  std::cout << "\nSaved " << options.out << ". Confirm it with a match before using it.\n";
  return 0;
}
