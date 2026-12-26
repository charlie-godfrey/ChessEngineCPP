#include "evaluate.h"
#include "makemove.h"
#include "model.h"
#include "movegen.h"
#include "nnue.h"
#include "nnue_format.h"
#include "position.h"
#include "record.h"
#include "check.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using namespace aurora;

void test_changed_params_reach_cached_pawn_scores() {
  Position position;
  CHECK(position.setFromFEN("4k3/pp3ppp/8/8/8/2P5/2P2PPP/4K3 w - - 0 1"));
  const EvalParams original = evalParams();
  const int before = evaluate(position);  // Fills the pawn cache.

  EvalParams changed = original;
  changed.doubled_pawn_penalty = -300;
  setEvalParams(changed);
  CHECK(evaluate(position) < before - 100);

  setEvalParams(original);
  CHECK(evaluate(position) == before);
  std::cout << "[OK] Parameter changes are not hidden by the pawn cache\n";
}

nnue_tools::Model random_model(std::uint32_t seed) {
  nnue_tools::Model model;
  model.randomise(seed);
  // Larger weights than a fresh network has, so that scores vary and some of the
  // hidden values reach both ends of their range.
  for (std::size_t i = 0; i < nnue_tools::Model::kHiddenAt; ++i) model.values[i] *= 6.0f;
  // Few activations are non-zero, so larger hidden weights keep the scores varied.
  for (std::size_t i = nnue_tools::Model::kHiddenAt; i < nnue_tools::Model::kHiddenBiasAt; ++i) {
    model.values[i] *= 20.0f;
  }
  for (std::size_t i = nnue_tools::Model::kL2At; i < nnue_tools::Model::kL2BiasAt; ++i) {
    model.values[i] *= 2.0f;
  }
  for (std::size_t i = nnue_tools::Model::kOutputAt; i < nnue_tools::Model::kOutputBiasAt; ++i) {
    model.values[i] *= 8.0f;
  }
  for (int b = 0; b < nnue::kOutputBuckets; ++b) {
    model.outputBias(b) = 0.1f * (b - 3);
    for (int j = 0; j < nnue::kHidden; ++j) model.hiddenBias(b, j) = 0.05f * (j % 5) - 0.05f;
    for (int k = 0; k < nnue::kL2; ++k) model.l2Bias(b, k) = 0.1f * (k % 7) - 0.1f;
  }
  for (int kind = 0; kind < nnue::kPositionKinds; ++kind) {
    model.head[kind] = static_cast<std::uint8_t>(kind * 7 % nnue::kOutputBuckets);
  }
  model.clip();
  // Round to what the file can hold, so that the engine has no excuse to differ.
  for (std::size_t i = 0; i < nnue_tools::Model::kHiddenBiasAt; ++i) {
    const float scale = i < nnue_tools::Model::kHiddenAt ? nnue::kQA : nnue::kQH;
    model.values[i] = std::round(model.values[i] * scale) / scale;
  }
  return model;
}

void write_bytes(const std::string& path, const std::string& bytes) {
  std::ofstream(path, std::ios::binary) << bytes;
}

std::string read_bytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

int fresh_eval(const Position& position) {
  Position rebuilt;
  CHECK(rebuilt.setFromFEN(position.toFEN()));
  return evaluate(rebuilt);
}

// Incremental accumulators must match a rebuild after every make and unmake.
void check_incremental(Position& position, int depth) {
  const int expected = fresh_eval(position);
  CHECK(evaluate(position) == expected);
  if (depth == 0) return;
  MoveList moves;
  generateLegalMoves(position, moves);
  for (std::size_t i = 0; i < moves.size(); ++i) {
    Undo undo;
    doMove(position, moves[i], undo);
    check_incremental(position, depth - 1);
    undoMove(position, moves[i], undo);
    CHECK(evaluate(position) == expected);
  }
}

const std::string kPath = "eval_tests_network.tmp";

const char* const kFens[] = {
  // Castling, promotions, captures and en passant for both sides.
  "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
  "r3k2r/8/8/3pP3/8/8/1p6/R3K2R w KQkq d6 0 1",
  "r3k2r/1P6/8/8/3Pp3/8/8/R3K2R b KQkq d3 0 1",
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "8/8/4k3/8/8/3QK3/8/8 b - - 0 1",
  // Kings that change zone or side of the board, and castling across the middle.
  "8/8/8/3k4/8/8/3K4/8 w - - 0 1",
  "r3k2r/pppq1ppp/8/8/8/8/PPPQ1PPP/R3K2R w KQkq - 0 1",
  "8/2k5/8/8/8/8/5K2/8 b - - 0 1",
};

void test_nnue_incremental_updates() {
  CHECK(nnue_tools::saveNetwork(random_model(1), kPath));
  CHECK(nnue::load(kPath));
  nnue::setEnabled(true);
  for (const char* fen : kFens) {
    Position position;
    CHECK(position.setFromFEN(fen));
    check_incremental(position, 2);

    // Several moves with no evaluation in between, then back up again.
    CHECK(position.setFromFEN(fen));
    Undo undo[6];
    Move played[6];
    int count = 0;
    for (; count < 6; ++count) {
      MoveList moves;
      generateLegalMoves(position, moves);
      if (moves.size() == 0) break;
      played[count] = moves[(count * 7 + 3) % moves.size()];
      doMove(position, played[count], undo[count]);
    }
    CHECK(evaluate(position) == fresh_eval(position));
    while (count > 0) {
      --count;
      undoMove(position, played[count], undo[count]);
      CHECK(evaluate(position) == fresh_eval(position));
    }
  }
  nnue::setEnabled(false);
  std::cout << "[OK] NNUE incremental updates\n";
}

// The same for the built-in network, the only one here whose threat weights are not zero.
void test_built_in_network_updates() {
  CHECK(nnue::loadDefault());
  nnue::setEnabled(true);
  for (const char* fen : kFens) {
    Position position;
    CHECK(position.setFromFEN(fen));
    check_incremental(position, 2);
  }
  nnue::setEnabled(false);
  std::cout << "[OK] Built-in network incremental updates\n";
}

// The engine must compute the network that was trained.
void test_engine_matches_trainer() {
  int lowest = 0;
  int highest = 0;
  nnue::setEnabled(true);
  for (std::uint32_t seed = 1; seed <= 5; ++seed) {
    const nnue_tools::Model model = random_model(seed);
    CHECK(nnue_tools::saveNetwork(model, kPath));
    CHECK(nnue::load(kPath));
    for (const char* fen : kFens) {
      Position position;
      CHECK(position.setFromFEN(fen));
      MoveList moves;
      generateLegalMoves(position, moves);
      for (std::size_t i = 0; i < moves.size(); ++i) {
        Undo undo;
        doMove(position, moves[i], undo);
        const nnue_tools::Record record = nnue_tools::makeRecord(position, 0);
        nnue_tools::Hidden acc;
        const float exact =
            nnue_tools::forward(model, nnue_tools::featuresOf(record), acc) * nnue::kScoreScale;
        const int white = evaluate(position);
        const int engine = position.side_to_move() == Color::White ? white : -white;
        if (std::abs(engine - exact) > 2.0f) {
          std::cerr << position.toFEN() << ": engine " << engine << " trainer " << exact << "\n";
        }
        CHECK(std::abs(engine - exact) <= 2.0f);
        lowest = std::min(lowest, engine);
        highest = std::max(highest, engine);

        // The stored record is the same position seen from White's side.
        Position unpacked;
        CHECK(unpacked.setFromFEN(nnue_tools::fenOf(record)));
        CHECK(evaluate(unpacked) == engine);
        undoMove(position, moves[i], undo);
      }
    }
  }
  CHECK(highest - lowest > 500);  // Otherwise the comparison proves little.
  nnue::setEnabled(false);
  std::cout << "[OK] Engine and trainer agree on the score\n";
}

// Compares the hand-written gradients with finite differences.
void test_gradients() {
  nnue_tools::Model model = random_model(3);
  Position position;
  CHECK(position.setFromFEN(kFens[0]));
  const nnue_tools::Features features =
      nnue_tools::featuresOf(nnue_tools::makeRecord(position, 0));
  nnue_tools::Hidden acc;
  nnue_tools::Model gradient;
  nnue_tools::forward(model, features, acc);
  nnue_tools::backward(model, features, acc, 1.0f, gradient);

  using nnue_tools::Model;
  std::vector<std::size_t> checked = {Model::kOutputBiasAt + model.head[features.kind]};
  for (std::size_t i = 0; i < nnue::kAccDim; i += 5) {
    checked.push_back(static_cast<std::size_t>(features.index[0][3]) * nnue::kAccDim + i);
    checked.push_back(static_cast<std::size_t>(features.index[1][7]) * nnue::kAccDim + i);
    checked.push_back(Model::kBiasAt + i);
    for (int j = 0; j < nnue::kHidden; j += 5) {
      if (i < Model::kHalf) {
        checked.push_back(Model::hiddenAt(model.head[features.kind], j) + i);
        checked.push_back(Model::hiddenAt(model.head[features.kind], j) + Model::kHalf + i);
      }
    }
  }
  const int head = model.head[features.kind];
  for (int j = 0; j < nnue::kHidden; ++j) {
    checked.push_back(Model::kHiddenBiasAt + head * nnue::kHidden + j);
  }
  for (int k = 0; k < nnue::kL2; ++k) {
    checked.push_back(Model::kL2BiasAt + head * nnue::kL2 + k);
    checked.push_back(Model::kOutputAt + head * nnue::kL2 + k);
    for (int i = k % 3; i < nnue::kL2Inputs; i += 3) {
      checked.push_back(static_cast<std::size_t>(model.l2(head, k) - model.values.data()) + i);
    }
  }
  const float centre = nnue_tools::forward(model, features, acc);
  int mismatches = 0;
  int kinks = 0;
  for (std::size_t i : checked) {
    constexpr float kStep = 1e-2f;
    const float original = model.values[i];
    model.values[i] = original + kStep;
    const float above = nnue_tools::forward(model, features, acc);
    model.values[i] = original - kStep;
    const float below = nnue_tools::forward(model, features, acc);
    model.values[i] = original;
    // A unit sitting exactly where its activation stops changing has a different
    // slope on each side, and a step that passes that point measures a mix of the two;
    // the computed gradient must then lie between them.
    const float rising = (above - centre) / kStep;
    const float falling = (centre - below) / kStep;
    const float computed = gradient.values[i];
    const bool smooth = std::abs(rising - falling) < 0.03f;
    if (smooth ? std::abs((rising + falling) / 2 - computed) >= 0.03f
               : computed <= std::min(rising, falling) - 0.03f ||
                     computed >= std::max(rising, falling) + 0.03f) {
      std::cout << "  gradient " << i << ": computed " << computed << ", measured " << rising
                << " above and " << falling << " below\n";
      ++mismatches;
    }
    kinks += smooth ? 0 : 1;
  }
  CHECK(mismatches == 0);
  CHECK(kinks * 20 < static_cast<int>(checked.size()));  // Most points must be smooth.
  std::cout << "[OK] Training gradients\n";
}

// The trainer's column-by-column passes must add up to the same outputs and
// gradients as forward() and backward(), however the columns are split.
void test_column_passes() {
  const nnue_tools::Model model = random_model(4);
  std::vector<nnue_tools::Features> features;
  for (const char* fen : kFens) {
    Position position;
    CHECK(position.setFromFEN(fen));
    features.push_back(nnue_tools::featuresOf(nnue_tools::makeRecord(position, 0)));
  }
  const std::size_t n = features.size();
  std::vector<std::uint32_t> pairs;
  for (std::size_t p = 0; p < n; ++p) {
    pairs.push_back(static_cast<std::uint32_t>(p * 2 + 1));  // Any order will do.
    pairs.push_back(static_cast<std::uint32_t>(p * 2));
  }
  std::vector<float> slope(n);
  std::vector<nnue_tools::Hidden> states(n);
  nnue_tools::Model expected;
  std::fill(expected.values.begin(), expected.values.end(), 0.0f);
  std::vector<float> outputs(n);
  for (std::size_t p = 0; p < n; ++p) {
    outputs[p] = nnue_tools::forward(model, features[p], states[p]);
    slope[p] = 0.25f + 0.1f * static_cast<float>(p);
    nnue_tools::backward(model, features[p], states[p], slope[p], expected);
  }
  constexpr int kHalf = nnue_tools::Model::kHalf;
  const int splits[] = {0, 16, 64, kHalf / 2, kHalf - 16, kHalf};
  std::vector<float> sums(n * nnue::kHidden, 0.0f);
  // d(loss)/d(z) for each hidden unit, as the trainer works it out.
  std::vector<float> unit_slopes(n * nnue::kHidden);
  std::vector<float> small(nnue_tools::Model::kSize - nnue_tools::Model::kHiddenBiasAt);
  for (std::size_t p = 0; p < n; ++p) {
    nnue_tools::tailBackward(model, model.head[features[p].kind], states[p].z.data(),
                             states[p].x.data(), states[p].u.data(), slope[p], small.data(),
                             unit_slopes.data() + p * nnue::kHidden);
  }
  nnue_tools::Model gradient;
  std::fill(gradient.values.begin(), gradient.values.end(), 0.0f);
  std::vector<float> hidden(2 * n * nnue::kAccDim);
  for (std::size_t s = 0; s + 1 < std::size(splits); ++s) {
    nnue_tools::forwardColumns(model, features.data(), pairs.data(), pairs.size(), splits[s],
                               splits[s + 1], sums.data(), hidden.data());
    nnue_tools::backwardColumns(model, features.data(), pairs.data(), pairs.size(),
                                splits[s], splits[s + 1], unit_slopes.data(), hidden.data(), gradient);
  }
  for (std::size_t p = 0; p < n; ++p) {
    for (int j = 0; j < nnue::kHidden; ++j) {
      const float z = sums[p * nnue::kHidden + j] +
                      model.hiddenBias(model.head[features[p].kind], j);
      CHECK(std::abs(z - states[p].z[j]) < 1e-3f * (1.0f + std::abs(z)));
    }
  }
  // The trainer adds the gradients of the hidden biases and later layers itself.
  float worst = 0.0f;
  for (std::size_t i = 0; i < nnue_tools::Model::kHiddenBiasAt; ++i) {
    worst = std::max(worst, std::abs(gradient.values[i] - expected.values[i]) /
                                (1.0f + std::abs(expected.values[i])));
  }
  CHECK(worst < 1e-4f);
  std::cout << "[OK] Trainer column passes\n";
}

void test_default_network() {
  CHECK(nnue::loadDefault());
  nnue::setEnabled(true);
  const auto score = [](const char* fen) {
    Position position;
    CHECK(position.setFromFEN(fen));
    return evaluate(position);  // From White's point of view.
  };
  CHECK(std::abs(score(kFens[3])) < 100);
  CHECK(score("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") > 400);
  CHECK(score("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1") > 400);
  CHECK(score("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1") < -400);
  // Swapping colours and side to move must only flip the sign.
  CHECK(score("r3k2r/8/8/3pP3/8/8/1p6/R3K2R w - - 0 1") ==
        -score("r3k2r/1P6/8/8/3Pp3/8/8/R3K2R b - - 0 1"));
  nnue::setEnabled(false);
  std::cout << "[OK] Built-in network\n";
}

void test_nnue_loading() {
  Position position;
  nnue::setEnabled(true);
  CHECK(nnue_tools::saveNetwork(random_model(1), kPath));
  const std::string good = read_bytes(kPath);
  CHECK(nnue::load(kPath));
  const int first = evaluate(position);

  // Bad files are refused and the old network stays in use.
  const auto refused = [&](const std::string& bytes) {
    write_bytes(kPath, bytes);
    return !nnue::load(kPath) && evaluate(position) == first;
  };
  CHECK(refused(""));
  CHECK(refused(good.substr(0, good.size() - 1)));
  CHECK(refused(good + "x"));
  std::string wrong_version = good;
  wrong_version[8] = 2;
  CHECK(refused(wrong_version));
  std::string overflowing = good;
  overflowing[sizeof(nnue::NnueHeader)] = '\xff';  // The first weight becomes 32767.
  overflowing[sizeof(nnue::NnueHeader) + 1] = '\x7f';
  CHECK(refused(overflowing));

  // A new network replaces accumulators cached from the old one.
  CHECK(nnue_tools::saveNetwork(random_model(2), kPath));
  CHECK(nnue::load(kPath));
  CHECK(evaluate(position) != first);
  CHECK(evaluate(position) == fresh_eval(position));
  nnue::setEnabled(false);
  std::cout << "[OK] NNUE loading\n";
}

}  // namespace

int main() {
  test_changed_params_reach_cached_pawn_scores();
  test_default_network();
  test_nnue_loading();
  test_nnue_incremental_updates();
  test_built_in_network_updates();
  test_engine_matches_trainer();
  test_gradients();
  test_column_passes();
  std::remove(kPath.c_str());
  return 0;
}
