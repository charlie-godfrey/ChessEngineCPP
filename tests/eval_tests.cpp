#include "evaluate.h"
#include "makemove.h"
#include "movegen.h"
#include "nnue.h"
#include "nnue_format.h"
#include "position.h"
#include "check.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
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

// A small-valued pseudo-random network, big enough to give varied scores.
void write_network(const std::string& path, std::uint32_t seed, bool truncated,
                   std::int32_t activation_max = 127) {
  nnue::NnueHeader header{};
  std::memcpy(header.magic, "AURNNUE", 8);
  header.feature_dim = nnue::kFeatureDim;
  header.acc_dim = nnue::kAccDim;
  header.h1_dim = nnue::kH1Dim;
  header.h2_dim = nnue::kH2Dim;
  header.in_scale = 2;
  header.out_scale = 16;
  header.activation_max = activation_max;

  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&header), sizeof(header));
  const auto write_weights = [&](std::size_t count, int range) {
    std::vector<std::int16_t> weights(count);
    for (auto& weight : weights) {
      seed = seed * 1664525u + 1013904223u;
      weight = static_cast<std::int16_t>(static_cast<int>((seed >> 8) % (2 * range + 1)) - range);
    }
    out.write(reinterpret_cast<const char*>(weights.data()),
              static_cast<std::streamsize>(count * sizeof(std::int16_t)));
  };
  write_weights(nnue::kAccDim, 500);
  write_weights(static_cast<std::size_t>(nnue::kFeatureDim) * nnue::kAccDim, 1000);
  if (truncated) return;
  write_weights(nnue::kH1Dim, 500);
  write_weights(static_cast<std::size_t>(nnue::kH1Dim) * nnue::kInputDim, 6);
  write_weights(nnue::kH2Dim, 500);
  write_weights(static_cast<std::size_t>(nnue::kH2Dim) * nnue::kH1Dim, 9);
  write_weights(nnue::kH2Dim, 200);
  const std::int32_t out_bias = 100;
  out.write(reinterpret_cast<const char*>(&out_bias), sizeof(out_bias));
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

void test_nnue() {
  const std::string path = "eval_tests_network.tmp";
  nnue::setEnabled(true);

  write_network(path, 1, true);
  CHECK(!nnue::load(path));
  CHECK(!nnue::isLoaded());
  CHECK(!nnue::enabled());
  write_network(path, 1, false, 128);
  CHECK(!nnue::load(path));  // Could overflow.

  write_network(path, 1, false);
  CHECK(nnue::load(path));
  CHECK(nnue::enabled());

  // Castling, promotions, captures and en passant for both sides.
  for (const char* fen : {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                          "r3k2r/8/8/3pP3/8/8/1p6/R3K2R w KQkq d6 0 1"}) {
    Position position;
    CHECK(position.setFromFEN(fen));
    check_incremental(position, 2);
  }

  // A failed load keeps the old network; a new one replaces cached state.
  Position position;
  const int first = evaluate(position);
  write_network(path, 2, true);
  CHECK(!nnue::load(path));
  CHECK(evaluate(position) == first);
  write_network(path, 2, false);
  CHECK(nnue::load(path));
  CHECK(evaluate(position) != first);
  CHECK(evaluate(position) == fresh_eval(position));

  nnue::setEnabled(false);
  std::remove(path.c_str());
  std::cout << "[OK] NNUE loading and incremental updates\n";
}

}  // namespace

int main() {
  test_changed_params_reach_cached_pawn_scores();
  test_nnue();
  return 0;
}
