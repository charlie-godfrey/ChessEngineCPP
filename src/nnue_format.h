#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The network, shared by the engine and the training tools so that they cannot
// disagree about it:
//
//   each side's view:  acc = bias + sum of the weights of every piece present,
//                      chosen by where that side's king stands (its king zone)
//   activation:        a[i] = clamp(acc[i], 0, 1) * clamp(acc[i + kAccDim / 2], 0, 1)
//                      for i < kAccDim / 2: the own side's, then the opponent's
//   hidden layer:      z[j] = hidden_bias[b][j] + a . hidden[b][j], for j < kHidden
//   its activation:    x = (clamp(z, 0, 1), clamp(z, 0, 1)^2), as in Stockfish
//   second layer:      y[k] = clamp(l2_bias[b][k] + x . l2[b][k], 0, 1), for k < kL2
//   score:             kScoreScale * (out_bias[b] + y . out[b])
//
// "Own" is the side to move, and b is the output head, chosen as Stockfish chooses
// its layer stack: from the stage of the game, which sides have a queen, where the
// pawns are and whether either side has two or more pieces. That makes 192 kinds
// of position, and a table in the network file maps each to one of the heads, so
// that rare kinds share the head of a similar common one. In the file, feature
// weights and biases are multiplied by kQA and hidden weights by kQH; the rest are
// floats, and tail() below computes them for both the engine and the trainer.
namespace aurora::nnue {

constexpr int kPieceFeatures = 12 * 64;
// Set by the AURORA_NNUE_KING_ZONES build option: 8, 12, 32, or the 3 of earlier networks.
#ifndef AURORA_NNUE_KING_ZONES
#define AURORA_NNUE_KING_ZONES 8
#endif
constexpr int kKingZones = AURORA_NNUE_KING_ZONES;
static_assert(kKingZones == 8 || kKingZones == 12 || kKingZones == 32 || kKingZones == 3);
constexpr int kFeatureDim = kKingZones * kPieceFeatures;
constexpr int kPositionKinds = 192;
constexpr int kOutputBuckets = 32;
// Set by the AURORA_NNUE_ACC_DIM build option; a multiple of 256.
#ifndef AURORA_NNUE_ACC_DIM
#define AURORA_NNUE_ACC_DIM 256
#endif
constexpr int kAccDim = AURORA_NNUE_ACC_DIM;
static_assert(kAccDim > 0 && kAccDim % 256 == 0);

// Threat inputs: which piece attacks which, from where to where. Their weights reach only
// the first kThreatDim / 2 units of each half of the accumulator; 0 leaves them out.
#ifndef AURORA_NNUE_THREAT_DIM
#define AURORA_NNUE_THREAT_DIM 0
#endif
constexpr int kThreatDim = AURORA_NNUE_THREAT_DIM;
static_assert(kThreatDim % 256 == 0 && kThreatDim <= kAccDim);
constexpr int kThreatFeatures = 59808;

constexpr int kHidden = 16;  // Units in the hidden layer of each head.
constexpr int kL2Inputs = 2 * kHidden;
constexpr int kL2 = 32;      // Units in the second layer of each head.

constexpr int kQA = 255;
constexpr int kQH = 512;
constexpr int kScoreScale = 400;

// Limits that keep the 16 and 32-bit inference sums from overflowing. The trainer
// clips its weights to them, and load() refuses networks that break them.
constexpr int kMaxFeatureWeight = 32767 / 33;  // 32 pieces and the bias
// Hidden weights are stored as int16; the engine works with them as floats.
constexpr int kMaxHiddenWeight = 32767;

// File layout: header; int16 feature weights [kFeatureDim][kAccDim], feature bias
// [kAccDim] and hidden weights [kOutputBuckets][kHidden][kAccDim]; float hidden
// biases [kOutputBuckets][kHidden], second layer weights [kOutputBuckets][kL2]
// [kL2Inputs] and biases [kOutputBuckets][kL2], output weights [kOutputBuckets][kL2]
// and output biases [kOutputBuckets]; and the uint8 head of each kind of position
// [kPositionKinds].
struct NnueHeader {
  char magic[8] = {'A', 'U', 'R', 'N', 'N', 'U', 'E', '\0'};
  std::uint32_t version = 8;
  std::uint32_t feature_dim = kFeatureDim;
  std::uint32_t acc_dim = kAccDim;
  std::uint32_t output_buckets = kOutputBuckets;
  std::uint32_t hidden = kHidden;
  std::uint32_t l2 = kL2;
  std::int32_t qa = kQA;
  std::int32_t qh = kQH;
  std::int32_t score_scale = kScoreScale;
};

// The layers after the hidden one, for one head: from the hidden units z, before
// activation, to the output (1.0 is kScoreScale centipawns). Leaves the second
// layer's inputs in x and its units, before clamping, in u, for the trainer.
inline float tail(const float* z, const float* l2, const float* l2_bias, const float* out,
                  float out_bias, float* x, float* u) {
  for (int j = 0; j < kHidden; ++j) {
    const float h = std::clamp(z[j], 0.0f, 1.0f);
    x[j] = h;
    x[kHidden + j] = h * h;
  }
  float sum = out_bias;
  for (int k = 0; k < kL2; ++k) {
    const float* weights = l2 + k * kL2Inputs;
    float v = l2_bias[k];
    for (int i = 0; i < kL2Inputs; ++i) v += x[i] * weights[i];
    u[k] = v;
    sum += std::clamp(v, 0.0f, 1.0f) * out[k];
  }
  return sum;
}

// King zones, seen from the side's own end with the king on files a-d (the board
// is mirrored when it is on e-h): on rank 1, the corner where a castled king
// stands (a-b), c and d; on rank 2, a-b and c-d; then rank 3, ranks 4-5 and
// ranks 6-8.
constexpr int kingZone(int rank, int file) {
  if (kKingZones == 3) return rank == 0 && file < 2 ? 0 : rank < 2 ? 1 : 2;
  // 12 zones: each of a-d on rank 1; a-b and c-d on ranks 2, 3 and 4; ranks 5-6; 7-8.
  if (kKingZones == 12) {
    if (rank == 0) return file;
    if (rank < 4) return 4 + 2 * (rank - 1) + (file < 2 ? 0 : 1);
    return rank < 6 ? 10 : 11;
  }
  if (kKingZones == 32) return rank * 4 + file;  // One for every square.
  if (rank == 0) return file < 2 ? 0 : file == 2 ? 1 : 2;
  if (rank == 1) return file < 2 ? 3 : 4;
  return rank == 2 ? 5 : rank < 5 ? 6 : 7;
}

// The zone of the three-zone networks (version 7 and before) that holds each of
// these zones, so that the trainer can start from one: the corner of rank 1; the
// rest of ranks 1-2; and everything further up.
constexpr int kOldKingZones = 3;
constexpr int oldKingZone(int zone) {
  if (kKingZones == 32) return zone < 2 ? 0 : zone < 8 ? 1 : 2;
  if (kKingZones == 12) return zone < 2 ? 0 : zone < 6 ? 1 : 2;
  return kKingZones == 3 ? zone : zone == 0 ? 0 : zone < 5 ? 1 : 2;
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

constexpr int kKingViews = kKingZones * 2;

// The kind of position, 0 to kPositionKinds - 1. `pieces` counts everything on the
// board; `layout` is 0 with pawns on both halves (files a-d and e-h), 1 with pawns
// on one half only and 2 with no pawns; `many` is whether either side has two or
// more pieces other than pawns and king.
constexpr int positionKind(int pieces, bool own_queen, bool opponent_queen, int layout,
                           bool many) {
  const int band = (pieces - 1) / 4 < 7 ? (pieces - 1) / 4 : 7;
  const int queens = 2 * (own_queen ? 1 : 0) + (opponent_queen ? 1 : 0);
  return ((band * 4 + queens) * 3 + layout) * 2 + (many ? 1 : 0);
}

constexpr std::uint64_t kQueenSide = 0x0f0f0f0f0f0f0f0full;  // Files a-d.

constexpr int pawnLayout(std::uint64_t pawns) {
  return !pawns ? 2 : (pawns & kQueenSide) && (pawns & ~kQueenSide) ? 0 : 1;
}

}  // namespace aurora::nnue
