#pragma once

#include <cstddef>
#include <cstdint>

// The network, shared by the engine and the training tools so that they cannot
// disagree about it:
//
//   each side's view:  acc = bias + sum of the 256 weights of every piece present
//   hidden value:      h = clamp(acc, 0, 1)^2
//   score:             kScoreScale * (out_bias + own h . out[0..255]
//                                              + opponent h . out[256..511])
//
// "Own" is the side to move. In the file, feature weights and biases are
// multiplied by kQA, output weights by kQB and the output bias by kQA * kQB.
namespace aurora::nnue {

constexpr int kFeatureDim = 12 * 64;
// Set by the AURORA_NNUE_ACC_DIM build option; a multiple of 256.
#ifndef AURORA_NNUE_ACC_DIM
#define AURORA_NNUE_ACC_DIM 256
#endif
constexpr int kAccDim = AURORA_NNUE_ACC_DIM;
static_assert(kAccDim > 0 && kAccDim % 256 == 0);

constexpr int kQA = 255;
constexpr int kQB = 64;
constexpr int kScoreScale = 400;

// Limits that keep the 16 and 32-bit inference sums from overflowing. The trainer
// clips its weights to them, and load() refuses networks that break them.
constexpr int kMaxFeatureWeight = 32767 / 33;  // 32 pieces and the bias
constexpr int kMaxOutputWeight = 32767 / kQA;

// File layout: header, feature weights [kFeatureDim][kAccDim], feature bias
// [kAccDim] and output weights [2 * kAccDim], all int16, then an int32 output bias.
struct NnueHeader {
  char magic[8] = {'A', 'U', 'R', 'N', 'N', 'U', 'E', '\0'};
  std::uint32_t version = 3;
  std::uint32_t feature_dim = kFeatureDim;
  std::uint32_t acc_dim = kAccDim;
  std::int32_t qa = kQA;
  std::int32_t qb = kQB;
  std::int32_t score_scale = kScoreScale;
};

// `perspective` and `color` are 0 for White and 1 for Black; `type` is 0-5 from
// pawn to king. Each side sees the board from its own end, own pieces first.
constexpr int featureIndex(int perspective, int color, int type, int square) {
  return ((color == perspective ? 0 : 6) + type) * 64 + (perspective == 0 ? square : square ^ 56);
}

}  // namespace aurora::nnue
