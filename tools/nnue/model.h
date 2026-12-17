#pragma once

#include "nnue_format.h"
#include "record.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace aurora::nnue_tools {

// The network in floating point, as it is trained. Also used for its gradients.
struct Model {
  static constexpr int kBuckets = nnue::kOutputBuckets;
  static constexpr int kHalf = nnue::kAccDim / 2;
  static constexpr int kInputs = 2 * kHalf;  // Into the hidden layer: kHalf a side.
  static constexpr std::size_t kFeatureWeights =
      static_cast<std::size_t>(nnue::kFeatureDim) * nnue::kAccDim;
  static constexpr std::size_t kBiasAt = kFeatureWeights;
  static constexpr std::size_t kHiddenAt = kBiasAt + nnue::kAccDim;
  static constexpr std::size_t kHiddenBiasAt =
      kHiddenAt + static_cast<std::size_t>(kBuckets) * nnue::kHidden * kInputs;
  static constexpr std::size_t kL2At = kHiddenBiasAt + kBuckets * nnue::kHidden;
  static constexpr std::size_t kL2BiasAt =
      kL2At + static_cast<std::size_t>(kBuckets) * nnue::kL2 * nnue::kL2Inputs;
  static constexpr std::size_t kOutputAt = kL2BiasAt + kBuckets * nnue::kL2;
  static constexpr std::size_t kOutputBiasAt = kOutputAt + kBuckets * nnue::kL2;
  static constexpr std::size_t kSize = kOutputBiasAt + kBuckets;

  std::vector<float> values = std::vector<float>(kSize, 0.0f);
  std::array<std::uint8_t, nnue::kPositionKinds> head{};  // Output head of each kind.

  float* feature(int index) {
    return values.data() + static_cast<std::size_t>(index) * nnue::kAccDim;
  }
  const float* feature(int index) const {
    return values.data() + static_cast<std::size_t>(index) * nnue::kAccDim;
  }
  float* bias() { return values.data() + kBiasAt; }
  const float* bias() const { return values.data() + kBiasAt; }
  // Weights from both sides' activations, own side's kHalf first, into hidden unit j.
  static constexpr std::size_t hiddenAt(int bucket, int j) {
    return kHiddenAt + (static_cast<std::size_t>(bucket) * nnue::kHidden + j) * kInputs;
  }
  float* hidden(int bucket, int j) { return values.data() + hiddenAt(bucket, j); }
  const float* hidden(int bucket, int j) const { return values.data() + hiddenAt(bucket, j); }
  float& hiddenBias(int bucket, int j) { return values[kHiddenBiasAt + bucket * nnue::kHidden + j]; }
  float hiddenBias(int bucket, int j) const {
    return values[kHiddenBiasAt + bucket * nnue::kHidden + j];
  }
  // Second layer: the weights of unit k, and its bias.
  float* l2(int bucket, int k) {
    return values.data() + kL2At + (static_cast<std::size_t>(bucket) * nnue::kL2 + k) * nnue::kL2Inputs;
  }
  const float* l2(int bucket, int k) const {
    return values.data() + kL2At + (static_cast<std::size_t>(bucket) * nnue::kL2 + k) * nnue::kL2Inputs;
  }
  float& l2Bias(int bucket, int k) { return values[kL2BiasAt + bucket * nnue::kL2 + k]; }
  float l2Bias(int bucket, int k) const { return values[kL2BiasAt + bucket * nnue::kL2 + k]; }
  float& output(int bucket, int k) { return values[kOutputAt + bucket * nnue::kL2 + k]; }
  float output(int bucket, int k) const { return values[kOutputAt + bucket * nnue::kL2 + k]; }
  float& outputBias(int bucket) { return values[kOutputBiasAt + bucket]; }
  float outputBias(int bucket) const { return values[kOutputBiasAt + bucket]; }

  void randomise(std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> feature_weight(0.0f, 1.0f / std::sqrt(768.0f));
    std::normal_distribution<float> hidden_weight(0.0f, 1.0f / std::sqrt(static_cast<float>(kInputs)));
    std::normal_distribution<float> output_weight(0.0f, 1.0f / std::sqrt(static_cast<float>(nnue::kL2)));
    std::fill(values.begin(), values.end(), 0.0f);
    for (std::size_t i = 0; i < kFeatureWeights; ++i) values[i] = feature_weight(rng);
    for (std::size_t i = kHiddenAt; i < kHiddenBiasAt; ++i) values[i] = hidden_weight(rng);
    std::normal_distribution<float> l2_weight(0.0f, 1.0f / std::sqrt(static_cast<float>(nnue::kL2Inputs)));
    for (std::size_t i = kHiddenBiasAt; i < kL2At; ++i) values[i] = 0.5f;  // Start active.
    for (std::size_t i = kL2At; i < kL2BiasAt; ++i) values[i] = l2_weight(rng);
    for (std::size_t i = kL2BiasAt; i < kOutputAt; ++i) values[i] = 0.5f;
    for (std::size_t i = kOutputAt; i < kOutputBiasAt; ++i) values[i] = output_weight(rng);
  }

  // Starts from an earlier network of the same width. From a version 5 file (no
  // hidden layer), only the accumulator. From a version 6 file (one hidden layer
  // of kHidden units) everything, with the new second layer set up so that the
  // network computes exactly what the old one did: unit j < kHidden passes on
  // clamp(z[j]) and has the old output weight, and the other units start with
  // small random weights and no say in the output. From version 7 or 8 files,
  // everything as it is. Files from version 6 on also bring their head table,
  // which `heads` then holds. Files with the three king zones of version 7 and
  // before give each zone here the weights of the old zone that holds it, which
  // again leaves what the network computes unchanged. Weights that `randomise`
  // set and the file does not have are kept.
  bool loadWarm(const std::string& path, bool& heads) {
    heads = false;
    std::ifstream in(path, std::ios::binary);
    char magic[8];
    std::uint32_t version = 0, feature_dim = 0, acc_dim = 0, buckets = 0, hidden = 0, l2_units = 0;
    std::int32_t qa = 0, q2 = 0, scale = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&feature_dim), 4);
    in.read(reinterpret_cast<char*>(&acc_dim), 4);
    in.read(reinterpret_cast<char*>(&buckets), 4);
    if (version >= 6) in.read(reinterpret_cast<char*>(&hidden), 4);
    if (version >= 7) in.read(reinterpret_cast<char*>(&l2_units), 4);
    in.read(reinterpret_cast<char*>(&qa), 4);
    in.read(reinterpret_cast<char*>(&q2), 4);
    in.read(reinterpret_cast<char*>(&scale), 4);
    const bool old_zones =
        feature_dim == static_cast<std::uint32_t>(nnue::kOldKingZones * nnue::kPieceFeatures);
    if (!in || std::string(magic, 7) != "AURNNUE" || version < 5 || version > 8 ||
        (feature_dim != static_cast<std::uint32_t>(nnue::kFeatureDim) && !old_zones) ||
        acc_dim != static_cast<std::uint32_t>(nnue::kAccDim) || qa != nnue::kQA ||
        buckets != static_cast<std::uint32_t>(kBuckets) ||
        (version >= 6 && (hidden != static_cast<std::uint32_t>(nnue::kHidden) || q2 != nnue::kQH)) ||
        (version >= 7 && l2_units != static_cast<std::uint32_t>(nnue::kL2))) {
      return false;
    }
    // The feature weights, then the rest of the int16 part.
    const std::size_t file_features = static_cast<std::size_t>(feature_dim) * nnue::kAccDim;
    const std::size_t rest = (version == 5 ? kHiddenAt : kHiddenBiasAt) - kBiasAt;
    std::vector<std::int16_t> weights(file_features + rest);
    in.read(reinterpret_cast<char*>(weights.data()),
            static_cast<std::streamsize>(weights.size() * sizeof(std::int16_t)));
    if (!in) return false;
    for (int f = 0; f < nnue::kFeatureDim; ++f) {
      const int zone = f / nnue::kPieceFeatures;
      const int from = (old_zones ? nnue::oldKingZone(zone) : zone) * nnue::kPieceFeatures +
                       f % nnue::kPieceFeatures;
      for (int i = 0; i < nnue::kAccDim; ++i) {
        feature(f)[i] = static_cast<float>(weights[static_cast<std::size_t>(from) * nnue::kAccDim + i]) / nnue::kQA;
      }
    }
    for (std::size_t i = 0; i < rest; ++i) {
      const std::size_t at = kBiasAt + i;
      values[at] = static_cast<float>(weights[file_features + i]) / (at < kHiddenAt ? nnue::kQA : nnue::kQH);
    }
    if (version == 5) return true;

    if (version >= 7) {
      in.read(reinterpret_cast<char*>(values.data() + kHiddenBiasAt),
              static_cast<std::streamsize>((kSize - kHiddenBiasAt) * sizeof(float)));
      in.read(reinterpret_cast<char*>(head.data()), sizeof(head));
      if (!in) return false;
      heads = true;
      return true;
    }

    std::vector<float> small(kBuckets * (2 * nnue::kHidden) + kBuckets);
    in.read(reinterpret_cast<char*>(small.data()),
            static_cast<std::streamsize>(small.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(head.data()), sizeof(head));
    if (!in) return false;
    std::mt19937 rng(12345);
    std::normal_distribution<float> small_weight(0.0f, 0.01f);
    for (int b = 0; b < kBuckets; ++b) {
      for (int j = 0; j < nnue::kHidden; ++j) {
        hiddenBias(b, j) = small[b * nnue::kHidden + j];
      }
      for (int k = 0; k < nnue::kL2; ++k) {
        float* w = l2(b, k);
        if (k < nnue::kHidden) {
          std::fill_n(w, nnue::kL2Inputs, 0.0f);
          w[k] = 1.0f;
          l2Bias(b, k) = 0.0f;
          output(b, k) = small[kBuckets * nnue::kHidden + b * nnue::kHidden + k];
        } else {
          for (int i = 0; i < nnue::kL2Inputs; ++i) w[i] = small_weight(rng);
          l2Bias(b, k) = 0.5f;
          output(b, k) = 0.0f;
        }
      }
      outputBias(b) = small[2 * kBuckets * nnue::kHidden + b];
    }
    heads = true;
    return true;
  }

  // Keeps weights [begin, end) inside the range their fixed-point version can hold.
  void clip(std::size_t begin = 0, std::size_t end = kSize) {
    constexpr float kFeatureLimit = static_cast<float>(nnue::kMaxFeatureWeight) / nnue::kQA;
    constexpr float kHiddenLimit = static_cast<float>(nnue::kMaxHiddenWeight) / nnue::kQH;
    for (std::size_t i = begin; i < std::min(end, kHiddenAt); ++i) {
      values[i] = std::clamp(values[i], -kFeatureLimit, kFeatureLimit);
    }
    for (std::size_t i = std::max(begin, kHiddenAt); i < std::min(end, kHiddenBiasAt); ++i) {
      values[i] = std::clamp(values[i], -kHiddenLimit, kHiddenLimit);
    }
  }
};

// Gives each of the commonest kinds of position its own output head, and each other
// kind the head of the most similar common one. `counts` is how often each kind
// occurs; kinds seen fewer than `minimum` times never get a head of their own.
inline std::array<std::uint8_t, nnue::kPositionKinds> chooseHeads(
    const std::array<std::uint64_t, nnue::kPositionKinds>& counts, std::uint64_t minimum) {
  std::array<int, nnue::kPositionKinds> order;
  for (int i = 0; i < nnue::kPositionKinds; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[a] > counts[b]; });
  std::vector<int> owners;  // The kind that owns each head.
  for (int kind : order) {
    if (static_cast<int>(owners.size()) == nnue::kOutputBuckets) break;
    if (counts[kind] >= minimum || owners.empty()) owners.push_back(kind);
  }
  // Kinds are ((band * 4 + queens) * 3 + layout) * 2 + many.
  const auto distance = [](int a, int b) {
    const int band = std::abs(a / 24 - b / 24);
    const int qa = a / 6 % 4, qb = b / 6 % 4;
    return band * 16 + ((qa ^ qb) & 2 ? 4 : 0) + ((qa ^ qb) & 1 ? 4 : 0) +
           (a / 2 % 3 != b / 2 % 3 ? 2 : 0) + (a % 2 != b % 2 ? 1 : 0);
  };
  std::array<std::uint8_t, nnue::kPositionKinds> head{};
  for (int kind = 0; kind < nnue::kPositionKinds; ++kind) {
    int best = 0;  // Owners are in order of frequency, so ties go to the commoner.
    for (int h = 1; h < static_cast<int>(owners.size()); ++h) {
      if (distance(kind, owners[h]) < distance(kind, owners[best])) best = h;
    }
    head[kind] = static_cast<std::uint8_t>(best);
  }
  return head;
}

inline float clamped(float x) { return std::min(1.0f, std::max(0.0f, x)); }
inline float clampSlope(float x) { return x > 0.0f && x < 1.0f ? 1.0f : 0.0f; }
inline bool hiddenActive(float z) { return z > 0.0f && z < 1.0f; }
constexpr int kHalf = Model::kHalf;

// The layers after the hidden one (nnue::tail): returns the output for the hidden
// units z of a position with this head, leaving what tailBackward() needs in x and u.
inline float tailForward(const Model& model, int bucket, const float* z, float* x, float* u) {
  const float* values = model.values.data();
  return nnue::tail(z, model.l2(bucket, 0), values + Model::kL2BiasAt + bucket * nnue::kL2,
                    values + Model::kOutputAt + bucket * nnue::kL2, model.outputBias(bucket), x, u);
}

// Adds d(out) * output_gradient for the hidden biases and every later weight to
// `small`, which is laid out like Model::values from Model::kHiddenBiasAt on, and
// leaves d(out) * output_gradient for each hidden unit z[j] in gz (zero when z[j] is
// clamped).
inline void tailBackward(const Model& model, int bucket, const float* z, const float* x,
                         const float* u, float output_gradient, float* small, float* gz) {
  constexpr std::size_t kBase = Model::kHiddenBiasAt;
  small[Model::kOutputBiasAt - kBase + bucket] += output_gradient;
  std::array<float, nnue::kL2Inputs> gx{};
  for (int k = 0; k < nnue::kL2; ++k) {
    small[Model::kOutputAt - kBase + bucket * nnue::kL2 + k] += output_gradient * clamped(u[k]);
    if (!hiddenActive(u[k])) continue;
    const float gu = output_gradient * model.output(bucket, k);
    small[Model::kL2BiasAt - kBase + bucket * nnue::kL2 + k] += gu;
    const float* weights = model.l2(bucket, k);
    float* weight_gradient =
        small + (Model::kL2At - kBase) +
        (static_cast<std::size_t>(bucket) * nnue::kL2 + k) * nnue::kL2Inputs;
    for (int i = 0; i < nnue::kL2Inputs; ++i) {
      weight_gradient[i] += gu * x[i];
      gx[i] += gu * weights[i];
    }
  }
  for (int j = 0; j < nnue::kHidden; ++j) {
    gz[j] = hiddenActive(z[j]) ? gx[j] + 2.0f * x[j] * gx[nnue::kHidden + j] : 0.0f;
    small[bucket * nnue::kHidden + j] += gz[j];  // The hidden bias.
  }
}

// What forward() leaves for backward().
struct Hidden {
  std::array<std::array<float, nnue::kAccDim>, 2> acc;  // [own, opponent], before activation
  std::array<float, nnue::kHidden> z;                   // Hidden units, before clamping
  std::array<float, nnue::kL2Inputs> x;                 // Second layer's inputs
  std::array<float, nnue::kL2> u;                       // Its units, before clamping
};

// Returns the raw output (1.0 is kScoreScale centipawns) for the side to move.
inline float forward(const Model& model, const Features& features, Hidden& state) {
  const int bucket = model.head[features.kind];
  std::array<float, Model::kInputs> a;
  for (int side = 0; side < 2; ++side) {
    float* values = state.acc[side].data();
    std::copy_n(model.bias(), nnue::kAccDim, values);
    for (int n = 0; n < features.count; ++n) {
      const float* weights = model.feature(features.index[side][n]);
      for (int i = 0; i < nnue::kAccDim; ++i) values[i] += weights[i];
    }
    for (int i = 0; i < kHalf; ++i) {
      a[side * kHalf + i] = clamped(values[i]) * clamped(values[i + kHalf]);
    }
  }
  for (int j = 0; j < nnue::kHidden; ++j) {
    const float* weights = model.hidden(bucket, j);
    float z = model.hiddenBias(bucket, j);
    for (int i = 0; i < Model::kInputs; ++i) z += a[i] * weights[i];
    state.z[j] = z;
  }
  return tailForward(model, bucket, state.z.data(), state.x.data(), state.u.data());
}

// Adds d(out) * output_gradient for every weight to `gradient`. `state` must come
// from forward() on the same features.
inline void backward(const Model& model, const Features& features, const Hidden& state,
                     float output_gradient, Model& gradient) {
  const int bucket = model.head[features.kind];
  std::array<float, nnue::kHidden> gz;
  tailBackward(model, bucket, state.z.data(), state.x.data(), state.u.data(), output_gradient,
               gradient.values.data() + Model::kHiddenBiasAt, gz.data());
  for (int side = 0; side < 2; ++side) {
    const float* values = state.acc[side].data();
    std::array<float, kHalf> da{};
    for (int j = 0; j < nnue::kHidden; ++j) {
      if (gz[j] == 0.0f) continue;
      const float* weights = model.hidden(bucket, j) + side * kHalf;
      float* weight_gradient = gradient.hidden(bucket, j) + side * kHalf;
      for (int i = 0; i < kHalf; ++i) {
        weight_gradient[i] += gz[j] * clamped(values[i]) * clamped(values[i + kHalf]);
        da[i] += gz[j] * weights[i];
      }
    }
    std::array<float, nnue::kAccDim> d;
    for (int i = 0; i < kHalf; ++i) {
      d[i] = da[i] * clampSlope(values[i]) * clamped(values[i + kHalf]);
      d[i + kHalf] = da[i] * clamped(values[i]) * clampSlope(values[i + kHalf]);
    }
    float* bias_gradient = gradient.bias();
    for (int i = 0; i < nnue::kAccDim; ++i) bias_gradient[i] += d[i];
    for (int n = 0; n < features.count; ++n) {
      float* feature_gradient = gradient.feature(features.index[side][n]);
      for (int i = 0; i < nnue::kAccDim; ++i) feature_gradient[i] += d[i];
    }
  }
}

// The trainer splits a batch's work by accumulator column rather than by position:
// each thread owns columns [first, last) of the first half of every weight row and
// their partners kHalf further on, so threads never write to the same weights and
// need no gradient copies of their own. `pairs` lists position * 2 + side, ideally
// grouped by king zone so that the rows in use stay in the cache.

// Adds each pair's share of the hidden units, from columns [first, last) and their
// partners, to out[position * kHidden + j], and keeps the accumulators, before
// activation, in row position * 2 + side of `hidden` (kAccDim floats a row) for
// backwardColumns().
inline void forwardColumns(const Model& model, const Features* features,
                           const std::uint32_t* pairs, std::size_t count, int first, int last,
                           float* out, float* hidden) {
  const int width = last - first;
  alignas(64) std::array<float, kHalf> a;
  for (std::size_t k = 0; k < count; ++k) {
    const std::uint32_t position = pairs[k] >> 1;
    const Features& f = features[position];
    const int side = static_cast<int>(pairs[k] & 1);
    float* row = hidden + static_cast<std::size_t>(pairs[k]) * nnue::kAccDim;
    for (int part = 0; part < 2; ++part) {
      const int offset = first + part * kHalf;
      float* values = row + offset;
      std::copy_n(model.bias() + offset, width, values);
      for (int n = 0; n < f.count; ++n) {
        const float* weights = model.feature(f.index[side][n]) + offset;
        for (int i = 0; i < width; ++i) values[i] += weights[i];
      }
    }
    for (int i = 0; i < width; ++i) {
      a[i] = clamped(row[first + i]) * clamped(row[first + kHalf + i]);
    }
    const int bucket = model.head[f.kind];
    float* z = out + static_cast<std::size_t>(position) * nnue::kHidden;
    for (int j = 0; j < nnue::kHidden; ++j) {
      const float* weights = model.hidden(bucket, j) + side * kHalf + first;
      float sum = 0.0f;
      for (int i = 0; i < width; ++i) sum += a[i] * weights[i];
      z[j] += sum;
    }
  }
}

// Adds to `gradient`, in columns [first, last) and their partners only, what
// backward() would for each pair, given d(loss)/d(z) for each position's hidden
// units in hidden_gradient (zero for a unit that is clamped), plus `sparsity` times
// the gradient of the sum of the pair's activations, which keeps most of them at
// zero so that the engine can skip them. Hidden and output biases and output
// weights are left to the caller.
inline void backwardColumns(const Model& model, const Features* features,
                            const std::uint32_t* pairs, std::size_t count, int first,
                            int last, const float* hidden_gradient, const float* hidden,
                            Model& gradient, float sparsity = 0.0f) {
  alignas(64) std::array<float, kHalf> low, high, da;
  alignas(64) std::array<float, nnue::kAccDim> d;
  const int width = last - first;
  for (std::size_t k = 0; k < count; ++k) {
    const std::uint32_t position = pairs[k] >> 1;
    const Features& f = features[position];
    const int side = static_cast<int>(pairs[k] & 1);
    const float* gz = hidden_gradient + static_cast<std::size_t>(position) * nnue::kHidden;
    const float* row = hidden + static_cast<std::size_t>(pairs[k]) * nnue::kAccDim;
    const int bucket = model.head[f.kind];
    for (int i = 0; i < width; ++i) {
      low[i] = clamped(row[first + i]);
      high[i] = clamped(row[first + kHalf + i]);
      da[i] = sparsity;
    }
    bool any = sparsity != 0.0f;
    for (int j = 0; j < nnue::kHidden; ++j) {
      if (gz[j] == 0.0f) continue;
      any = true;
      const float g = gz[j];
      const float* weights = model.hidden(bucket, j) + side * kHalf + first;
      float* weight_gradient = gradient.hidden(bucket, j) + side * kHalf + first;
      for (int i = 0; i < width; ++i) {
        weight_gradient[i] += g * low[i] * high[i];
        da[i] += g * weights[i];
      }
    }
    if (!any) continue;
    for (int i = 0; i < width; ++i) {
      d[i] = da[i] * clampSlope(row[first + i]) * high[i];
      d[kHalf + i] = da[i] * low[i] * clampSlope(row[first + kHalf + i]);
    }
    for (int part = 0; part < 2; ++part) {
      const int offset = first + part * kHalf;
      const float* slope = d.data() + part * kHalf;
      float* bias_gradient = gradient.bias() + offset;
      for (int i = 0; i < width; ++i) bias_gradient[i] += slope[i];
      for (int n = 0; n < f.count; ++n) {
        float* feature_gradient = gradient.feature(f.index[side][n]) + offset;
        for (int i = 0; i < width; ++i) feature_gradient[i] += slope[i];
      }
    }
  }
}

// Converts to fixed point and writes the file the engine loads.
inline bool saveNetwork(const Model& model, const std::string& path) {
  std::vector<std::int16_t> weights(Model::kHiddenBiasAt);
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const int scale = i < Model::kHiddenAt ? nnue::kQA : nnue::kQH;
    weights[i] = static_cast<std::int16_t>(std::lround(model.values[i] * scale));
  }
  const nnue::NnueHeader header;
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&header), sizeof(header));
  out.write(reinterpret_cast<const char*>(weights.data()),
            static_cast<std::streamsize>(weights.size() * sizeof(weights[0])));
  // Hidden biases, output weights and output biases, already in file order.
  out.write(reinterpret_cast<const char*>(model.values.data() + Model::kHiddenBiasAt),
            static_cast<std::streamsize>((Model::kSize - Model::kHiddenBiasAt) * sizeof(float)));
  out.write(reinterpret_cast<const char*>(model.head.data()), sizeof(model.head));
  out.close();
  return static_cast<bool>(out);
}

}  // namespace aurora::nnue_tools
