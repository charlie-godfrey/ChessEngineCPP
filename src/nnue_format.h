#pragma once

#include <cstddef>
#include <cstdint>

// The network, shared by the engine and the training tools so that they cannot
// disagree about it:
//
//   each side's view:  acc = bias + sum of the weights of every piece present,
//                      chosen by where that side's king stands (its king zone)
//   hidden value:      h = clamp(acc, 0, 1)^2
//   score:             kScoreScale * (out_bias[b] + own h . out[b][0]
//                                                 + opponent h . out[b][1])
//
// "Own" is the side to move, and b is the output bucket, set by how many pieces
// are left. In the file, feature weights and biases are multiplied by kQA, output
// weights by kQB and output biases by kQA * kQB.
namespace aurora::nnue {

constexpr int kPieceFeatures = 12 * 64;
constexpr int kKingZones = 5;
constexpr int kFeatureDim = kKingZones * kPieceFeatures;
constexpr int kOutputBuckets = 8;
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
// [kAccDim] and output weights [kOutputBuckets][2][kAccDim], all int16, then the
// int32 output biases [kOutputBuckets].
struct NnueHeader {
  char magic[8] = {'A', 'U', 'R', 'N', 'N', 'U', 'E', '\0'};
  std::uint32_t version = 4;
  std::uint32_t feature_dim = kFeatureDim;
  std::uint32_t acc_dim = kAccDim;
  std::uint32_t output_buckets = kOutputBuckets;
  std::int32_t qa = kQA;
  std::int32_t qb = kQB;
  std::int32_t score_scale = kScoreScale;
};

// King zones, seen from the side's own end with the king on files a-d (the board
// is mirrored when it is on e-h). Rank 1 is split into the corner, where a
// castled king stands, and the centre.
//   rank 1: a-b zone 0, c-d zone 1;  rank 2: zone 2;  ranks 3-4: zone 3;  5-8: zone 4
constexpr int kingZone(int rank, int file) {
  return rank == 0 ? (file < 2 ? 0 : 1) : rank == 1 ? 2 : rank < 4 ? 3 : 4;
}

// How a side's view depends on its king: the zone times two, plus 1 if mirrored.
// Its accumulator can only be updated move by move while this stays the same.
// `perspective` is 0 for White and 1 for Black; `king` is a square, a1 = 0.
constexpr int kingView(int perspective, int king) {
  const int square = perspective == 0 ? king : king ^ 56;
  const int file = square & 7;
  const bool mirrored = file >= 4;
  return kingZone(square >> 3, mirrored ? 7 - file : file) * 2 + (mirrored ? 1 : 0);
}

// `color` is 0 for White and 1 for Black; `type` is 0-5 from pawn to king; `view`
// comes from kingView(). Each side sees the board from its own end, own pieces
// first.
constexpr int featureIndex(int perspective, int view, int color, int type, int square) {
  int oriented = perspective == 0 ? square : square ^ 56;
  if (view & 1) oriented ^= 7;
  return (view >> 1) * kPieceFeatures + ((color == perspective ? 0 : 6) + type) * 64 + oriented;
}

// Output buckets by the number of pieces on the board, kings included.
constexpr int outputBucket(int pieces) {
  const int bucket = (pieces - 2) / 4;
  return bucket < 0 ? 0 : bucket >= kOutputBuckets ? kOutputBuckets - 1 : bucket;
}

}  // namespace aurora::nnue
