// Tunes the search parameters by self-play with SPSA: every game pair moves all
// parameters a little in a random direction for one side and the opposite way for the
// other, and the result nudges them towards the winner.
//
// Games use a fixed number of nodes per move, so other programs running on the
// machine do not disturb the result. They start from a book of openings (--book,
// one line of UCI moves per opening) or else from eight random moves. --only picks
// the parameters to tune and --except leaves some out; the rest keep their starting
// values. The values saved at the end are the average over the last part of the run
// (--average), which smooths out the random wandering of the final steps.
//
// --screen measures features instead of tuning: in every pair one side has each
// feature on or off at random and the other side has the opposite, so every pair
// says something about every feature. It reports what each is worth in Elo, averaged
// over the others being on and off. Fixed nodes hide what a feature costs in speed.
//
// The exact state is saved every minute, and on Ctrl-C or a kill, in the --out file's
// name plus ".state". The same command then continues where the run stopped.
#include "evaluate.h"
#include "movegen.h"
#include "nnue.h"
#include "params.h"
#include "position.h"
#include "search.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <set>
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
  std::string params;  // Starting point; the built-in values if empty.
  std::string out = "spsa_params.json";
  std::string book;     // Openings, one line of UCI moves each.
  std::string only;     // Comma-separated names of the parameters (or features) to use.
  std::string except;   // The same for those to leave out.
  bool screen = false;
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
  int level = 0;    // Plies in a row, after the first 50, that both called it even.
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
    level = ply >= 50 && std::abs(score) <= 10 ? level + 1 : 0;
    if (level >= 10) return 0;

    position.apply_move(move);
    keys.push_back(position.key());
  }
  return 0;
}

bool parse(int argc, char** argv, Options& options) {
  for (int i = 1; i < argc; i += 2) {
    const std::string arg = argv[i];
    if (arg == "--screen") {
      options.screen = true;
      --i;
      continue;
    }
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
    else if (arg == "--except") options.except = value;
    else if (arg == "--average") options.average = std::atof(value);
    else return false;
  }
  return options.pairs > 0 && options.nodes > 0 && options.threads > 0 &&
         options.average >= 0.0 && options.average <= 1.0;
}

// A feature of the search and the values that switch it off.
struct Feature {
  const char* name;
  std::vector<std::pair<int SearchParams::*, int>> off;
};

const std::vector<Feature>& featureList() {
  using P = SearchParams;
  static const std::vector<Feature> list = {
    {"double_extensions", {{&P::se_max_double, 0}}},  // And triple ones.
    {"triple_extensions", {{&P::se_triple_margin, 1000}}},
    {"negative_extensions", {{&P::se_negative, 0}}},
    {"cut_node_negative_extensions", {{&P::se_cut_negative, 0}}},
    {"lmr_ttpv", {{&P::lmr_ttpv, 0}}},
    {"lmr_tt_capture", {{&P::lmr_tt_capture, 0}}},
    {"lmr_cutoffs", {{&P::lmr_cutoffs, 0}}},
    {"lmr_correction", {{&P::lmr_correction, 0}}},
    {"lmr_research_bonus", {{&P::lmr_research_bonus, 0}}},
    {"hindsight_extension", {{&P::hindsight_extension, 0}}},
    {"hindsight_reduction", {{&P::hindsight_margin, 2000}}},
    {"tt_eval", {{&P::tt_eval, 0}}},
    {"rfp_blend", {{&P::rfp_blend, 0}}},
    {"nmp_verification", {{&P::nmp_verify_depth, 64}}},
    {"nmp_tt_guard", {{&P::nmp_tt_guard, 0}}},
    {"nmp_margin", {{&P::nmp_depth_margin, 0}, {&P::nmp_base, 0}}},
    {"history_pruning", {{&P::hist_prune_depth, 0}}},
    {"history_threats", {{&P::history_threats, 0}}},
    {"correction_minor", {{&P::correction_minor, 0}}},
    {"correction_major", {{&P::correction_major, 0}}},
    {"correction_continuation", {{&P::correction_continuation, 0}}},
    {"futility_history", {{&P::futility_history, 0}}},
    {"lmp_history", {{&P::lmp_history, 0}}},
    {"see_history", {{&P::see_history, 0}}},
    {"see_capture_history", {{&P::see_capture_history, 0}}},
    {"q_see_margin", {{&P::q_see_margin, 0}}},
    {"q_move_limit", {{&P::q_move_limit, 8}}},
    {"q_evasion_history", {{&P::q_evasion_history, 0}}},
    {"q_futility", {{&P::q_futility_margin, 2000}}},
    {"fifty_scale", {{&P::fifty_scale, 2000}}},
    {"material_scale", {{&P::material_scale, 0}}},
    {"optimism", {{&P::optimism, 0}}},
    {"eval_diff_history", {{&P::eval_diff_history, 0}}},
    {"check_bonus", {{&P::check_bonus, 0}}},
    {"cont_base", {{&P::cont_base, 0}}},
    {"see_checks", {{&P::see_checks, 0}}},
    {"tt_replace", {{&P::tt_replace, 0}}},
    {"surprise_bonus", {{&P::surprise_bonus, 0}}},
    {"pv_prune", {{&P::pv_prune, 0}}},
    {"corr_fail_low", {{&P::corr_fail_low, 0}}},
    {"see_pins", {{&P::see_pins, 0}}},
    {"asp_low_beta", {{&P::asp_low_beta, 0}}},
  };
  return list;
}

// The names in a comma-separated list. Complains about any that is not in `known`.
bool parseNames(const std::string& text, const std::set<std::string>& known,
                std::set<std::string>& names) {
  std::istringstream in(text);
  std::string name;
  while (std::getline(in, name, ',')) {
    if (!known.count(name)) {
      std::cerr << "Unknown name: " << name << "\n";
      return false;
    }
    names.insert(name);
  }
  return true;
}

// Everything that changes during a run.
struct State {
  int next = 0;           // The next pair to start.
  std::set<int> playing;  // Started and not finished; played again after a restart.
  int finished = 0;
  int draws = 0;
  // Tuning: the values, and their sums after each pair of the last part of the run.
  std::vector<double> value;
  std::vector<double> sum;
  int summed = 0;
  // Screening, for each feature: the sum of the pair results, as seen by the side that
  // has it, and the sum of all squared results.
  std::vector<long long> score;
  long long squares = 0;
};

// Writes a new file and renames it, so that a crash leaves the old or the new one.
bool save(const std::string& path, const std::string& run, const State& state) {
  const std::string temporary = path + ".tmp";
  {
    std::ofstream out(temporary);
    out << std::setprecision(17) << run << "\n"
        << state.next << ' ' << state.finished << ' ' << state.draws << ' ' << state.summed << ' '
        << state.squares << "\n" << state.playing.size();
    for (int k : state.playing) out << ' ' << k;
    out << "\n";
    for (std::size_t i = 0; i < state.value.size(); ++i) {
      out << state.value[i] << ' ' << state.sum[i] << ' ' << state.score[i] << "\n";
    }
    out << "end\n" << std::flush;
    if (!out) return false;
  }
  return std::rename(temporary.c_str(), path.c_str()) == 0;
}

enum class Loaded { None, Yes, Wrong };

// Fills in `state`, whose vectors have the right size. Wrong is a damaged file or one
// from a run with other settings.
Loaded load(const std::string& path, const std::string& run, State& state) {
  std::ifstream in(path);
  if (!in) return Loaded::None;
  std::string line;
  std::getline(in, line);
  if (line != run) return Loaded::Wrong;
  std::size_t count = 0;
  in >> state.next >> state.finished >> state.draws >> state.summed >> state.squares >> count;
  for (std::size_t i = 0; in && i < count; ++i) {
    int k = 0;
    in >> k;
    state.playing.insert(k);
  }
  for (std::size_t i = 0; i < state.value.size(); ++i) {
    in >> state.value[i] >> state.sum[i] >> state.score[i];
  }
  in >> line;
  return in && line == "end" ? Loaded::Yes : Loaded::Wrong;
}

volatile std::sig_atomic_t g_stop = 0;

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse(argc, argv, options)) {
    std::cerr << "Usage: spsa [--pairs 10000] [--nodes 8000] [--threads N] [--rate 0.5]\n"
                 "            [--params start.json] [--out spsa_params.json] [--seed N]\n"
                 "            [--book openings.uci] [--only name,name,...] [--except name,name,...]\n"
                 "            [--average 0.25] [--screen]\n";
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

  std::set<std::string> known, only, except;
  if (options.screen) {
    for (const Feature& feature : featureList()) known.insert(feature.name);
  } else {
    for (const SearchParamInfo& info : searchParamList()) {
      if (info.step != 0) known.insert(info.name);
    }
  }
  if (!parseNames(options.only, known, only) || !parseNames(options.except, known, except)) return 1;
  const auto wanted = [&](const char* name) {
    return (only.empty() || only.count(name)) && !except.count(name);
  };

  std::vector<SearchParamInfo> tuned;
  std::vector<Feature> features;
  std::vector<std::string> names;
  State state;
  if (options.screen) {
    for (const Feature& feature : featureList()) {
      if (!wanted(feature.name)) continue;
      const bool on = std::any_of(feature.off.begin(), feature.off.end(), [&](const auto& setting) {
        return start.search.*setting.first != setting.second;
      });
      if (!on) {
        std::cout << feature.name << " is already off: left out" << std::endl;
        continue;
      }
      features.push_back(feature);
      names.push_back(feature.name);
      state.value.push_back(0.0);
    }
  } else {
    for (const SearchParamInfo& info : searchParamList()) {
      if (info.step == 0 || !wanted(info.name)) continue;
      tuned.push_back(info);
      names.push_back(info.name);
      state.value.push_back(start.search.*info.value);
    }
  }
  const std::size_t count = names.size();
  if (count == 0) {
    std::cerr << "Nothing to " << (options.screen ? "screen" : "tune") << "\n";
    return 1;
  }
  state.sum.assign(count, 0.0);
  state.score.assign(count, 0);
  std::cout << (options.screen ? "Screening " : "Tuning ") << count << ":";
  for (const std::string& name : names) std::cout << " " << name;
  std::cout << std::endl;

  // What must be the same for a saved state to belong to this run.
  std::ostringstream run;
  run << (options.screen ? "screen" : "tune") << " pairs " << options.pairs << " nodes " << options.nodes
      << " seed " << options.seed << " rate " << options.rate << " average " << options.average
      << " openings " << book.size() << " names";
  for (const std::string& name : names) run << ' ' << name;
  run << " start " << engineParamsToJson(start);
  const std::string state_path = options.out + ".state";
  switch (load(state_path, run.str(), state)) {
    case Loaded::None: break;
    case Loaded::Yes:
      std::cout << "Continuing after " << state.finished << " pairs" << std::endl;
      break;
    case Loaded::Wrong:
      std::cerr << state_path << " is damaged or from a run with other settings. Use another --out, "
                << "or move it away to start again.\n";
      return 1;
  }

  std::mutex mutex;
  std::set<int> again = state.playing;  // Interrupted pairs, to be played first.
  const int average_from = options.pairs - static_cast<int>(options.average * options.pairs);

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
      params.search.*tuned[i].value = static_cast<int>(std::lround(state.value[i]));
    }
    return params;
  };
  const auto averaged = [&] {
    EngineParams params = current();
    if (state.summed == 0) return params;
    for (std::size_t i = 0; i < tuned.size(); ++i) {
      params.search.*tuned[i].value = static_cast<int>(std::lround(state.sum[i] / state.summed));
    }
    return params;
  };
  // What each feature is worth, best first. A result is the points one side won by in
  // the pair, -2 to 2; near an even score a point is worth 400 / ln 10 Elo. The side
  // with a feature on is as likely to have any other feature on as off, so the rest
  // only adds noise.
  const auto report = [&] {
    std::ostringstream out;
    if (state.finished == 0) return out.str();
    std::vector<std::size_t> order(count);
    for (std::size_t i = 0; i < count; ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return state.score[a] > state.score[b]; });
    const double n = state.finished;
    const double elo = 400.0 / std::log(10.0);
    out << std::fixed << std::setprecision(1);
    for (std::size_t i : order) {
      const double mean = state.score[i] / n;
      const double error = 1.96 * std::sqrt(std::max(0.0, state.squares / n - mean * mean) / n);
      out << "  " << std::left << std::setw(30) << names[i] << std::right << std::showpos
          << std::setw(7) << mean * elo << std::noshowpos << " +- " << error * elo << "\n";
    }
    return out.str();
  };

  const auto work = [&] {
    Search plus, minus;
    plus.resizeTT(4);
    minus.resizeTT(4);
    std::vector<int> direction(count);
    while (true) {
      int k;
      SearchParams plus_params = start.search, minus_params = start.search;
      std::mt19937_64 rng;
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (!again.empty()) {
          k = *again.begin();
          again.erase(again.begin());
        } else if (state.next < options.pairs) {
          k = state.next++;
          state.playing.insert(k);
        } else {
          return;
        }
        rng.seed(options.seed * 1000003ULL + static_cast<std::uint64_t>(k));
        for (std::size_t i = 0; i < count; ++i) direction[i] = rng() >> 63 ? 1 : -1;
        for (std::size_t i = 0; i < features.size(); ++i) {
          SearchParams& without = direction[i] > 0 ? minus_params : plus_params;
          for (const auto& [setting, off] : features[i].off) without.*setting = off;
        }
        for (std::size_t i = 0; i < tuned.size(); ++i) {
          const double shift = direction[i] * perturbation(k) * tuned[i].step;
          // Rounding at random keeps small shifts of small integers meaningful.
          const auto rounded = [&](double x) {
            const double fraction = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            return std::clamp(static_cast<int>(std::floor(x + fraction)), tuned[i].min,
                              tuned[i].max);
          };
          plus_params.*tuned[i].value = rounded(state.value[i] + shift);
          minus_params.*tuned[i].value = rounded(state.value[i] - shift);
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
        state.value[i] = std::clamp(state.value[i] + gain(k) * result * direction[i] * tuned[i].step,
                                    static_cast<double>(tuned[i].min), static_cast<double>(tuned[i].max));
      }
      for (std::size_t i = 0; i < features.size(); ++i) state.score[i] += result * direction[i];
      state.squares += result * result;
      state.draws += result == 0;
      state.playing.erase(k);
      ++state.finished;
      if (state.finished > average_from && !options.screen) {
        for (std::size_t i = 0; i < count; ++i) state.sum[i] += state.value[i];
        ++state.summed;
      }
      if (state.finished % std::max(1, options.pairs / 40) == 0 || state.finished == options.pairs) {
        std::cout << state.finished << " pairs (" << 100LL * state.draws / state.finished << "% level):";
        if (options.screen) {
          std::cout << "\n" << report();
        } else {
          for (std::size_t i = 0; i < count; ++i) {
            std::cout << " " << names[i] << "=" << std::lround(state.value[i]);
          }
          std::cout << "\n";
          std::ofstream(options.out) << engineParamsToJson(current()) << "\n";
        }
        std::cout << std::flush;
      }
    }
  };

  const auto save_now = [&] {
    if (!save(state_path, run.str(), state)) std::cerr << "Cannot write " << state_path << std::endl;
  };
  std::signal(SIGINT, [](int) { g_stop = 1; });
  std::signal(SIGTERM, [](int) { g_stop = 1; });
  std::atomic<int> running{options.threads};
  std::vector<std::thread> workers;
  for (int i = 0; i < options.threads; ++i) {
    workers.emplace_back([&] {
      work();
      --running;
    });
  }
  auto saved = std::chrono::steady_clock::now();
  while (running > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto now = std::chrono::steady_clock::now();
    if (!g_stop && now - saved < std::chrono::minutes(1)) continue;
    std::lock_guard<std::mutex> lock(mutex);
    save_now();
    saved = now;
    if (g_stop) {
      std::cout << "Stopped after " << state.finished << " pairs; the same command continues." << std::endl;
      std::_Exit(130);  // The games being played are played again.
    }
  }
  for (std::thread& worker : workers) worker.join();
  save_now();

  if (options.screen) {
    std::ofstream(options.out) << "Elo of each feature after " << state.finished << " pairs:\n" << report();
    std::cout << "Saved " << options.out << "\n";
    return 0;
  }
  const EngineParams result = averaged();
  std::ofstream(options.out) << engineParamsToJson(result) << "\n";
  std::cout << "Average of the last " << state.summed << " pairs:";
  for (std::size_t i = 0; i < count; ++i) std::cout << " " << names[i] << "=" << result.search.*tuned[i].value;
  std::cout << "\nSaved " << options.out << ". Confirm it with a match before using it.\n";
  return 0;
}
