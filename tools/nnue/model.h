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
  static constexpr std::size_t kFeatureWeights =
      static_cast<std::size_t>(nnue::kFeatureDim) * nnue::kAccDim;
  static constexpr std::size_t kBiasAt = kFeatureWeights;
  static constexpr std::size_t kOutputAt = kBiasAt + nnue::kAccDim;
  static constexpr std::size_t kOutputBiasAt =
      kOutputAt + static_cast<std::size_t>(nnue::kOutputBuckets) * 2 * nnue::kAccDim;
  static constexpr std::size_t kSize = kOutputBiasAt + nnue::kOutputBuckets;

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
  static constexpr std::size_t outputAt(int bucket, int side) {
    return kOutputAt + (static_cast<std::size_t>(bucket) * 2 + side) * nnue::kAccDim;
  }
  float* output(int bucket, int side) { return values.data() + outputAt(bucket, side); }
  const float* output(int bucket, int side) const { return values.data() + outputAt(bucket, side); }
  float& outputBias(int bucket) { return values[kOutputBiasAt + bucket]; }
  float outputBias(int bucket) const { return values[kOutputBiasAt + bucket]; }

  void randomise(std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> feature_weight(0.0f, 1.0f / std::sqrt(768.0f));
    std::normal_distribution<float> output_weight(0.0f, 1.0f / std::sqrt(2.0f * nnue::kAccDim));
    std::fill(values.begin(), values.end(), 0.0f);
    for (std::size_t i = 0; i < kFeatureWeights; ++i) values[i] = feature_weight(rng);
    for (std::size_t i = kOutputAt; i < kOutputBiasAt; ++i) values[i] = output_weight(rng);
  }

  // Keeps weights [begin, end) inside the range their fixed-point version can hold.
  void clip(std::size_t begin = 0, std::size_t end = kSize) {
    constexpr float kFeatureLimit = static_cast<float>(nnue::kMaxFeatureWeight) / nnue::kQA;
    constexpr float kOutputLimit = static_cast<float>(nnue::kMaxOutputWeight) / nnue::kQB;
    for (std::size_t i = begin; i < std::min(end, kOutputAt); ++i) {
      values[i] = std::clamp(values[i], -kFeatureLimit, kFeatureLimit);
    }
    for (std::size_t i = std::max(begin, kOutputAt); i < std::min(end, kOutputBiasAt); ++i) {
      values[i] = std::clamp(values[i], -kOutputLimit, kOutputLimit);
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

using Hidden = std::array<std::array<float, nnue::kAccDim>, 2>;

// Returns the raw output (1.0 is kScoreScale centipawns) for the side to move and
// leaves the accumulators, before activation, in `acc`.
inline float forward(const Model& model, const Features& features, Hidden& acc) {
  const int bucket = model.head[features.kind];
  float out = model.outputBias(bucket);
  for (int view = 0; view < 2; ++view) {
    float* values = acc[view].data();
    std::copy_n(model.bias(), nnue::kAccDim, values);
    for (int n = 0; n < features.count; ++n) {
      const float* weights = model.feature(features.index[view][n]);
      for (int i = 0; i < nnue::kAccDim; ++i) values[i] += weights[i];
    }
    const float* weights = model.output(bucket, view);
    float sum = 0.0f;
    for (int i = 0; i < nnue::kAccDim; ++i) {
      const float h = std::min(1.0f, std::max(0.0f, values[i]));
      sum += h * h * weights[i];
    }
    out += sum;
  }
  return out;
}

// Adds d(out) * output_gradient for every weight to `gradient`. `acc` must come
// from forward() on the same features.
inline void backward(const Model& model, const Features& features, const Hidden& acc,
                     float output_gradient, Model& gradient) {
  const int bucket = model.head[features.kind];
  gradient.outputBias(bucket) += output_gradient;
  for (int view = 0; view < 2; ++view) {
    const float* values = acc[view].data();
    const float* weights = model.output(bucket, view);
    float* weight_gradient = gradient.output(bucket, view);
    std::array<float, nnue::kAccDim> d;
    for (int i = 0; i < nnue::kAccDim; ++i) {
      const float h = std::min(1.0f, std::max(0.0f, values[i]));
      weight_gradient[i] += output_gradient * h * h;
      // The slope of clamp(x, 0, 1)^2 is 2x inside the range and 0 outside it.
      d[i] = values[i] < 1.0f ? output_gradient * weights[i] * 2.0f * h : 0.0f;
    }
    float* bias_gradient = gradient.bias();
    for (int i = 0; i < nnue::kAccDim; ++i) bias_gradient[i] += d[i];
    for (int n = 0; n < features.count; ++n) {
      float* feature_gradient = gradient.feature(features.index[view][n]);
      for (int i = 0; i < nnue::kAccDim; ++i) feature_gradient[i] += d[i];
    }
  }
}

// The trainer splits a batch's work by accumulator column rather than by position:
// each thread owns columns [first, last) of every weight row, so threads never write
// to the same weights and need no gradient copies of their own. `pairs` lists
// position * 2 + side, ideally grouped by king zone so that the rows in use stay in
// the cache.

// Adds each pair's share of the output, from columns [first, last), to out[position],
// and keeps the accumulators, before activation, in row position * 2 + side of
// `hidden` (kAccDim floats a row) for backwardColumns().
inline void forwardColumns(const Model& model, const Features* features,
                           const std::uint32_t* pairs, std::size_t count, int first, int last,
                           float* out, float* hidden) {
  const int width = last - first;
  for (std::size_t k = 0; k < count; ++k) {
    const Features& f = features[pairs[k] >> 1];
    const int side = static_cast<int>(pairs[k] & 1);
    float* values = hidden + static_cast<std::size_t>(pairs[k]) * nnue::kAccDim + first;
    std::copy_n(model.bias() + first, width, values);
    for (int n = 0; n < f.count; ++n) {
      const float* weights = model.feature(f.index[side][n]) + first;
      for (int i = 0; i < width; ++i) values[i] += weights[i];
    }
    const float* weights = model.output(model.head[f.kind], side) + first;
    float sum = 0.0f;
    for (int i = 0; i < width; ++i) {
      const float h = std::min(1.0f, std::max(0.0f, values[i]));
      sum += h * h * weights[i];
    }
    out[pairs[k] >> 1] += sum;
  }
}

// Adds to `gradient`, in columns [first, last) only, what backward() would for each
// pair, given each position's d(loss)/d(output) in output_gradient. The output
// biases are left to the caller.
inline void backwardColumns(const Model& model, const Features* features,
                            const std::uint32_t* pairs, std::size_t count, int first,
                            int last, const float* output_gradient, const float* hidden,
                            Model& gradient) {
  alignas(64) std::array<float, nnue::kAccDim> d;
  const int width = last - first;
  float* bias_gradient = gradient.bias() + first;
  for (std::size_t k = 0; k < count; ++k) {
    const std::uint32_t position = pairs[k] >> 1;
    const Features& f = features[position];
    const int side = static_cast<int>(pairs[k] & 1);
    const float g = output_gradient[position];
    const float* values = hidden + static_cast<std::size_t>(pairs[k]) * nnue::kAccDim + first;
    const int bucket = model.head[f.kind];
    const float* weights = model.output(bucket, side) + first;
    float* weight_gradient = gradient.output(bucket, side) + first;
    for (int i = 0; i < width; ++i) {
      const float h = std::min(1.0f, std::max(0.0f, values[i]));
      weight_gradient[i] += g * h * h;
      d[i] = values[i] < 1.0f ? g * weights[i] * 2.0f * h : 0.0f;
      bias_gradient[i] += d[i];
    }
    for (int n = 0; n < f.count; ++n) {
      float* feature_gradient = gradient.feature(f.index[side][n]) + first;
      for (int i = 0; i < width; ++i) feature_gradient[i] += d[i];
    }
  }
}

// Converts to fixed point and writes the file the engine loads.
inline bool saveNetwork(const Model& model, const std::string& path) {
  std::vector<std::int16_t> weights(Model::kOutputBiasAt);
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const int scale = i < Model::kOutputAt ? nnue::kQA : nnue::kQB;
    weights[i] = static_cast<std::int16_t>(std::lround(model.values[i] * scale));
  }
  std::array<std::int32_t, nnue::kOutputBuckets> output_bias;
  for (int b = 0; b < nnue::kOutputBuckets; ++b) {
    output_bias[b] =
        static_cast<std::int32_t>(std::lround(model.outputBias(b) * nnue::kQA * nnue::kQB));
  }
  const nnue::NnueHeader header;

  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&header), sizeof(header));
  out.write(reinterpret_cast<const char*>(weights.data()),
            static_cast<std::streamsize>(weights.size() * sizeof(weights[0])));
  out.write(reinterpret_cast<const char*>(output_bias.data()), sizeof(output_bias));
  out.write(reinterpret_cast<const char*>(model.head.data()), sizeof(model.head));
  out.close();
  return static_cast<bool>(out);
}

}  // namespace aurora::nnue_tools
