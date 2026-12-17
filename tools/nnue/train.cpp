// Trains the network on records from nnue_sample, on the CPU.
#include "evaluate.h"
#include "model.h"
#include "nnue.h"
#include "position.h"
#include "record.h"

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

using namespace aurora;
using namespace aurora::nnue_tools;

namespace {

constexpr std::size_t kChunk = 1 << 20;  // Records read from disk at a time.

struct Options {
  std::string data;
  std::string out = "aurora.nnue";
  double positions = 2e9;  // Total to train on, counting repeats.
  std::size_t batch = 16384;
  std::size_t held_out = 1000000;
  float lr = 1e-3f;
  float final_lr = 1e-5f;
  int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  std::uint32_t seed = 1;
  float sparsity = 0.0f;  // Cost of each non-zero activation.
  std::string init;       // Version 5 or 6 network to start from (see Model::loadWarm).
  std::string held_out_from;  // Another file whose start to hold out, instead of the data's.
  double from = 0;            // Train only on records [from, to) of the data (0: all).
  double to = 0;
  float wdl = 1.0f;           // Weight of the score against the game result, where known.
  float result_scale = 90.0f; // Centipawns in score = sigmoid(cp / this) for game results.
};

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float targetOf(const Record& record) {
  return sigmoid(static_cast<float>(record.score) / nnue::kScoreScale);
}

// What the trainer aims for: the score, or with --wdl below 1, a blend of the
// score and the game result where the record has one (see convert.cpp). They are
// blended as expected scores, with result_scale relating centipawns to expected
// score in these games, and the blend is turned back into centipawns, so that the
// network's scores keep their size.
float trainingTarget(const Record& record, const Options& options) {
  if (options.wdl >= 1.0f || record.reserved[1] != 1) return targetOf(record);
  const float result = static_cast<float>(record.reserved[0]) * 0.5f;  // 0, 0.5 or 1
  const float expected =
      options.wdl * sigmoid(static_cast<float>(record.score) / options.result_scale) +
      (1.0f - options.wdl) * result;
  const float logit = std::log(expected / (1.0f - expected));
  return sigmoid(logit * options.result_scale / nnue::kScoreScale);
}

// Reads the training part of the file over and over, one chunk ahead.
class Reader {
 public:
  Reader(const std::string& path, std::size_t skip, std::size_t end)
      : in_(path, std::ios::binary), skip_(skip), end_(end), at_(skip) {
    in_.seekg(static_cast<std::streamoff>(skip * sizeof(Record)));
    next_ = std::async(std::launch::async, [this] { return read(); });
  }

  std::vector<Record> chunk() {
    std::vector<Record> records = next_.get();
    next_ = std::async(std::launch::async, [this] { return read(); });
    return records;
  }

 private:
  std::vector<Record> read() {
    std::vector<Record> records(kChunk);
    std::size_t have = 0;
    while (have < kChunk) {
      const std::size_t want = std::min(kChunk - have, end_ - at_);
      in_.read(reinterpret_cast<char*>(records.data() + have),
               static_cast<std::streamsize>(want * sizeof(Record)));
      const std::size_t got = static_cast<std::size_t>(in_.gcount()) / sizeof(Record);
      have += got;
      at_ += got;
      if (got < want || at_ >= end_) {
        in_.clear();
        in_.seekg(static_cast<std::streamoff>(skip_ * sizeof(Record)));
        at_ = skip_;
      }
    }
    return records;
  }

  std::ifstream in_;
  std::size_t skip_;
  std::size_t end_;
  std::size_t at_;
  std::future<std::vector<Record>> next_;
};

// Runs body(thread, begin, end) over [0, count) on several threads.
template <class Body>
void parallel(int threads, std::size_t count, Body body) {
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; ++t) {
    workers.emplace_back([=] { body(t, count * t / threads, count * (t + 1) / threads); });
  }
  for (std::thread& worker : workers) worker.join();
}

double heldOutLoss(const Model& model, const std::vector<Record>& records, int threads) {
  std::vector<double> sums(threads, 0.0);
  parallel(threads, records.size(), [&](int t, std::size_t begin, std::size_t end) {
    Hidden acc;
    double sum = 0.0;
    for (std::size_t i = begin; i < end; ++i) {
      const float error =
          sigmoid(forward(model, featuresOf(records[i]), acc)) - targetOf(records[i]);
      sum += error * error;
    }
    sums[t] = sum;
  });
  double total = 0.0;
  for (double sum : sums) total += sum;
  return total / static_cast<double>(records.size());
}

// Loads the finished file into the engine and compares it with the float model and
// with the hand-crafted evaluation on held-out positions.
bool report(const Model& model, const Options& options, const std::vector<Record>& held_out) {
  if (!nnue::load(options.out)) {
    std::cerr << "The engine refused " << options.out << "\n";
    return false;
  }
  const std::size_t count = std::min<std::size_t>(held_out.size(), 100000);
  double difference = 0.0, worst = 0.0, engine_loss = 0.0, classic_loss = 0.0;
  double classic_size = 0.0, engine_size = 0.0;
  std::size_t used = 0;
  Position position;
  Hidden acc;
  for (std::size_t i = 0; i < count; ++i) {
    if (!position.setFromFEN(fenOf(held_out[i]))) continue;
    ++used;
    nnue::setEnabled(true);
    const double engine = evaluate(position);  // White is always to move.
    nnue::setEnabled(false);
    const double classic = evaluate(position);
    const double exact = forward(model, featuresOf(held_out[i]), acc) * nnue::kScoreScale;
    difference += std::abs(engine - exact);
    worst = std::max(worst, std::abs(engine - exact));
    const double target = targetOf(held_out[i]);
    const auto squared = [target](double cp) {
      const double error = 1.0 / (1.0 + std::exp(-cp / nnue::kScoreScale)) - target;
      return error * error;
    };
    engine_loss += squared(engine);
    classic_loss += squared(classic);
    engine_size += std::min(std::abs(engine), 1000.0);
    classic_size += std::min(std::abs(classic), 1000.0);
  }
  const double n = static_cast<double>(std::max<std::size_t>(1, used));
  std::cout << "On " << used << " held-out positions:\n"
            << "  engine against trainer: " << difference / n << " cp apart on average, " << worst
            << " at most\n"
            << "  loss: network " << engine_loss / n << ", hand-crafted " << classic_loss / n << "\n"
            << "  average score size: network " << engine_size / n << ", hand-crafted "
            << classic_size / n << "\n";
  return true;
}

bool parse(int argc, char** argv, Options& options) {
  for (int i = 1; i < argc; i += 2) {
    const std::string arg = argv[i];
    if (i + 1 >= argc) return false;
    const char* value = argv[i + 1];
    if (arg == "--data") options.data = value;
    else if (arg == "--out") options.out = value;
    else if (arg == "--positions") options.positions = std::atof(value);
    else if (arg == "--batch") options.batch = std::strtoull(value, nullptr, 10);
    else if (arg == "--held-out") options.held_out = std::strtoull(value, nullptr, 10);
    else if (arg == "--lr") options.lr = static_cast<float>(std::atof(value));
    else if (arg == "--final-lr") options.final_lr = static_cast<float>(std::atof(value));
    else if (arg == "--threads") options.threads = std::atoi(value);
    else if (arg == "--seed") options.seed = static_cast<std::uint32_t>(std::atoi(value));
    else if (arg == "--init") options.init = value;
    else if (arg == "--held-out-from") options.held_out_from = value;
    else if (arg == "--sparsity") options.sparsity = static_cast<float>(std::atof(value));
    else if (arg == "--from") options.from = std::atof(value);
    else if (arg == "--to") options.to = std::atof(value);
    else if (arg == "--wdl") options.wdl = static_cast<float>(std::atof(value));
    else if (arg == "--result-scale") options.result_scale = static_cast<float>(std::atof(value));
    else return false;
  }
  return !options.data.empty() && options.batch >= 1 && options.batch <= kChunk &&
         options.threads >= 1 && options.positions >= 1 && options.wdl > 0.0f &&
         options.wdl <= 1.0f && options.result_scale > 0.0f;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse(argc, argv, options)) {
    std::cerr << "Usage: nnue_train --data <records> [--out aurora.nnue] [--positions 2e9]\n"
                 "                  [--batch 16384] [--lr 1e-3] [--final-lr 1e-5]\n"
                 "                  [--held-out 1000000] [--threads N] [--seed N] [--sparsity 0]\n"
                 "                  [--init <version 5 or 6 network>]\n"
                 "                  [--held-out-from <records>] [--from N] [--to N]\n"
                 "                  [--wdl 1] [--result-scale 90]\n";
    return 1;
  }

  std::ifstream data(options.data, std::ios::binary | std::ios::ate);
  const std::size_t total = data ? static_cast<std::size_t>(data.tellg()) / sizeof(Record) : 0;
  if (total < 2) {
    std::cerr << "No records in " << options.data << "\n";
    return 1;
  }
  // The file is shuffled, so its start is a fair sample. It is never trained on.
  // With --held-out-from, the sample comes from the start of that file instead (which
  // the data must then leave out) and all of the data is trained on.
  std::vector<Record> held_out(std::min(options.held_out, total / 10 + 1));
  std::size_t skip = held_out.size();
  if (!options.held_out_from.empty()) {
    data.close();
    data.open(options.held_out_from, std::ios::binary);
    skip = 0;
  }
  data.seekg(0);
  data.read(reinterpret_cast<char*>(held_out.data()),
            static_cast<std::streamsize>(held_out.size() * sizeof(Record)));
  if (!data) {
    std::cerr << "Cannot read the held-out positions\n";
    return 1;
  }
  data.close();
  // With --held-out-from, --from and --to pick part of the data to train on.
  std::size_t end = total;
  if (!options.held_out_from.empty()) {
    skip = std::min(total - 1, static_cast<std::size_t>(options.from));
    if (options.to > 0) end = std::clamp(static_cast<std::size_t>(options.to), skip + 1, total);
  }
  if (end - skip < options.batch) {
    std::cerr << "Too few records to train on\n";
    return 1;
  }
  std::cout << end - skip << " training and " << held_out.size()
            << " held-out positions, " << options.threads << " threads" << std::endl;

  Model model;
  model.randomise(options.seed);
  bool heads_loaded = false;
  if (!options.init.empty()) {
    if (!model.loadWarm(options.init, heads_loaded)) {
      std::cerr << "Cannot start from " << options.init << "\n";
      return 1;
    }
    std::cout << (heads_loaded ? "Network and heads from " : "Accumulator from ")
              << options.init << std::endl;
  }
  {
    // The file is shuffled, so its first 20 million records show how common each
    // kind of position is. A head needs at least 0.2% of the positions.
    std::array<std::uint64_t, nnue::kPositionKinds> counts{};
    std::ifstream sample(options.data, std::ios::binary);
    std::vector<Record> records(1 << 20);
    std::uint64_t seen = 0;
    while (seen < 20000000 && sample.read(reinterpret_cast<char*>(records.data()),
                                          static_cast<std::streamsize>(records.size() * sizeof(Record)))) {
      for (const Record& record : records) ++counts[featuresOf(record).kind];
      seen += records.size();
    }
    if (seen == 0) {
      for (const Record& record : held_out) ++counts[featuresOf(record).kind];
      seen = held_out.size();
    }
    if (!heads_loaded) model.head = chooseHeads(counts, seen / 500);
    std::uint64_t own = 0;
    for (int kind = 0; kind < nnue::kPositionKinds; ++kind) {
      bool owner = true;
      for (int other = 0; other < nnue::kPositionKinds; ++other) {
        if (model.head[other] == model.head[kind] && counts[other] > counts[kind]) owner = false;
      }
      if (owner && counts[kind] >= seen / 500) own += counts[kind];
    }
    std::cout << "Output heads: " << 100.0 * static_cast<double>(own) / static_cast<double>(seen)
              << "% of positions are of a kind with its own head" << std::endl;
  }
  Model first_moment, second_moment, gradient;
  const int threads = options.threads;
  std::vector<Features> features(options.batch);
  std::vector<std::uint32_t> pairs(2 * options.batch);  // position * 2 + side, by king zone
  // Each thread's share of every position's hidden units, before the biases.
  std::vector<std::vector<float>> partial(threads,
                                          std::vector<float>(options.batch * nnue::kHidden));
  std::vector<float> hidden_gradient(options.batch * nnue::kHidden);
  // Each thread's gradients for the hidden biases, output weights and output biases.
  constexpr std::size_t kSmall = Model::kSize - Model::kHiddenBiasAt;
  std::vector<std::vector<float>> small_gradients(threads, std::vector<float>(kSmall));
  std::vector<float> hidden(2 * options.batch * nnue::kAccDim);
  std::vector<double> losses(options.threads, 0.0);  // For the current batch.
  double loss_sum = 0.0;                             // Since the last report.
  double usual_loss = 0.0;                           // Moving average per batch.
  Model best;
  double best_loss = std::numeric_limits<double>::infinity();

  const std::size_t batches =
      std::max<std::size_t>(1, static_cast<std::size_t>(options.positions / options.batch));
  const std::size_t report_every = std::max<std::size_t>(1, batches / 40);
  Reader reader(options.data, skip, end);
  std::vector<Record> chunk = reader.chunk();
  std::size_t at = 0;
  std::size_t step = 0;
  float lr = options.lr;
  const auto start = std::chrono::steady_clock::now();

  // Runs on one thread while the others wait between batches.
  const auto after_batch = [&]() noexcept {
    ++step;
    at += options.batch;
    if (at + options.batch > chunk.size()) {
      chunk = reader.chunk();
      at = 0;
    }
    const float progress = static_cast<float>(step) / static_cast<float>(batches);
    lr = options.final_lr +
         (options.lr - options.final_lr) * 0.5f * (1.0f + std::cos(3.14159265f * progress));

    double batch_loss = 0.0;
    for (double sum : losses) batch_loss += sum / static_cast<double>(options.batch);
    loss_sum += batch_loss;
    // A healthy run never jumps once it has settled, so say exactly where it did.
    if (step > 1000 && batch_loss > 1.3 * usual_loss) {
      std::cout << "warning: loss jumped from " << usual_loss << " to " << batch_loss
                << " at batch " << step << std::endl;
    }
    usual_loss = step == 1 ? batch_loss : 0.98 * usual_loss + 0.02 * batch_loss;
    if (step % report_every != 0 && step != batches) return;

    const std::size_t since = step % report_every == 0 ? report_every : step % report_every;
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double seen = static_cast<double>(step * options.batch);
    const double held_out_loss = heldOutLoss(model, held_out, options.threads);
    if (!std::all_of(model.values.begin(), model.values.end(),
                     [](float value) { return std::isfinite(value); })) {
      std::cerr << "The weights are no longer finite; stopping" << std::endl;
      std::exit(1);
    }
    std::cout << std::setprecision(5) << seen / 1e6 << "M positions, loss "
              << loss_sum / static_cast<double>(since) << ", held out " << held_out_loss << ", "
              << static_cast<int>(seen / seconds / 1000) << "k/s, "
              << static_cast<int>((static_cast<double>(batches) / step - 1.0) * seconds / 60)
              << " min left" << std::endl;
    loss_sum = 0.0;
    if (held_out_loss < best_loss) {
      best_loss = held_out_loss;
      best = model;
      if (!saveNetwork(best, options.out)) std::cerr << "Cannot write " << options.out << std::endl;
    }
  };
  // Groups the pairs by the king zone their rows belong to.
  const auto group_pairs = [&]() noexcept {
    std::array<std::size_t, nnue::kKingZones + 1> starts{};
    const auto zone = [&](std::size_t p, int side) {
      return features[p].index[side][0] / nnue::kPieceFeatures;
    };
    for (std::size_t p = 0; p < options.batch; ++p) {
      for (int side = 0; side < 2; ++side) ++starts[zone(p, side) + 1];
    }
    for (int z = 0; z < nnue::kKingZones; ++z) starts[z + 1] += starts[z];
    for (std::size_t p = 0; p < options.batch; ++p) {
      for (int side = 0; side < 2; ++side) {
        pairs[starts[zone(p, side)]++] = static_cast<std::uint32_t>(p * 2 + side);
      }
    }
  };
  // The gradients that every column shares.
  const auto output_bias_gradients = [&]() noexcept {
    float* total = gradient.values.data() + Model::kHiddenBiasAt;
    std::fill_n(total, kSmall, 0.0f);
    for (const std::vector<float>& mine : small_gradients) {
      for (std::size_t i = 0; i < kSmall; ++i) total[i] += mine[i];
    }
  };
  std::barrier features_ready(threads, group_pairs);
  std::barrier outputs_ready(threads);
  std::barrier errors_ready(threads, output_bias_gradients);
  std::barrier gradients_ready(threads);
  std::barrier batch_done(threads, after_batch);

  parallel(threads, Model::kSize, [&](int t, std::size_t begin, std::size_t end) {
    // This thread's columns of each half of the accumulator, in whole cache lines.
    const int first = Model::kHalf / 16 * t / threads * 16;
    const int last = Model::kHalf / 16 * (t + 1) / threads * 16;
    const std::size_t mine = options.batch * t / threads;
    const std::size_t mine_end = options.batch * (t + 1) / threads;
    std::vector<float>& out = partial[t];
    for (std::size_t n = 0; n < batches; ++n) {
      for (std::size_t p = mine; p < mine_end; ++p) features[p] = featuresOf(chunk[at + p]);
      std::fill(out.begin(), out.end(), 0.0f);
      for (int part = 0; part < 2; ++part) {
        const int offset = first + part * Model::kHalf;
        for (int f = 0; f < nnue::kFeatureDim; ++f) {
          std::fill_n(gradient.feature(f) + offset, last - first, 0.0f);
        }
        std::fill_n(gradient.bias() + offset, last - first, 0.0f);
      }
      for (int b = 0; b < nnue::kOutputBuckets; ++b) {
        for (int j = 0; j < nnue::kHidden; ++j) {
          for (int side = 0; side < 2; ++side) {
            std::fill_n(gradient.hidden(b, j) + side * Model::kHalf + first, last - first, 0.0f);
          }
        }
      }
      features_ready.arrive_and_wait();

      forwardColumns(model, features.data(), pairs.data(), pairs.size(), first, last,
                     out.data(), hidden.data());
      outputs_ready.arrive_and_wait();

      double loss = 0.0;
      float* small = small_gradients[t].data();
      std::fill_n(small, kSmall, 0.0f);
      for (std::size_t p = mine; p < mine_end; ++p) {
        const int bucket = model.head[features[p].kind];
        std::array<float, nnue::kHidden> z;
        std::array<float, nnue::kL2Inputs> x;
        std::array<float, nnue::kL2> u;
        for (int j = 0; j < nnue::kHidden; ++j) {
          z[j] = model.hiddenBias(bucket, j);
          for (int other = 0; other < threads; ++other) z[j] += partial[other][p * nnue::kHidden + j];
        }
        const float prediction = sigmoid(tailForward(model, bucket, z.data(), x.data(), u.data()));
        const float error = prediction - trainingTarget(chunk[at + p], options);
        loss += error * error;
        const float g = 2.0f * error * prediction * (1.0f - prediction);
        tailBackward(model, bucket, z.data(), x.data(), u.data(), g, small,
                     hidden_gradient.data() + p * nnue::kHidden);
      }
      losses[t] = loss;
      errors_ready.arrive_and_wait();

      backwardColumns(model, features.data(), pairs.data(), pairs.size(), first, last,
                      hidden_gradient.data(), hidden.data(), gradient,
                      options.sparsity);
      gradients_ready.arrive_and_wait();

      // Adam, with each thread updating its own slice of the weights.
      constexpr float kBeta1 = 0.9f, kBeta2 = 0.999f, kEpsilon = 1e-8f;
      const float correct1 = 1.0f / (1.0f - std::pow(kBeta1, static_cast<float>(n + 1)));
      const float correct2 = 1.0f / (1.0f - std::pow(kBeta2, static_cast<float>(n + 1)));
      const float scale = 1.0f / static_cast<float>(options.batch);
      const float* sum = gradient.values.data();
      float* m = first_moment.values.data();
      float* v = second_moment.values.data();
      float* w = model.values.data();
      for (std::size_t i = begin; i < end; ++i) {
        const float g = sum[i] * scale;
        m[i] = kBeta1 * m[i] + (1.0f - kBeta1) * g;
        v[i] = kBeta2 * v[i] + (1.0f - kBeta2) * g * g;
        w[i] -= lr * m[i] * correct1 / (std::sqrt(v[i] * correct2) + kEpsilon);
      }
      model.clip(begin, end);
      batch_done.arrive_and_wait();
    }
  });

  return report(best, options, held_out) ? 0 : 1;
}
