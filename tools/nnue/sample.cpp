// Turns the Lichess evaluation dump (lichess_db_eval.jsonl) into a shuffled file of
// training records. The result depends only on the input and the options, not on
// the number of threads.
#include "position.h"
#include "record.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace aurora;
using namespace aurora::nnue_tools;

namespace {

constexpr int kMaxLabel = 3000;  // Also used for forced mates.
constexpr std::size_t kBlockBytes = 16 << 20;
constexpr int kBuckets = 128;

struct Best {
  int depth = -1;
  int score = 0;  // From White's point of view.
  std::string_view move;
};

bool parseInt(std::string_view text, std::size_t at, int& value) {
  return at < text.size() &&
         std::from_chars(text.data() + at, text.data() + text.size(), value).ec == std::errc{};
}

// The deepest analysis in a line. Entries look like
//   {"pvs":[{"cp":69,"line":"f7g7 e6e2"},...],"knodes":4189972,"depth":46}
// with the best move first and "mate" in place of "cp" for forced mates.
Best deepestEval(std::string_view line) {
  constexpr std::string_view kPvs = "\"pvs\":[{", kDepth = "\"depth\":", kCp = "\"cp\":",
                             kMate = "\"mate\":", kLine = "\"line\":\"";
  Best best;
  std::size_t at = line.find(kPvs);
  while (at != std::string_view::npos) {
    const std::size_t next = line.find(kPvs, at + 1);
    const std::string_view entry = line.substr(at, next == line.npos ? line.npos : next - at);
    at = next;

    int depth = 0;
    const std::size_t depth_at = entry.find(kDepth);
    if (depth_at == entry.npos || !parseInt(entry, depth_at + kDepth.size(), depth) ||
        depth <= best.depth) {
      continue;
    }
    const std::string_view first = entry.substr(0, entry.find('}'));
    const std::size_t cp_at = first.find(kCp);
    const std::size_t mate_at = first.find(kMate);
    const std::size_t line_at = first.find(kLine);
    int score = 0;
    if (line_at == first.npos) continue;
    if (cp_at != first.npos && parseInt(first, cp_at + kCp.size(), score)) {
      score = std::clamp(score, -kMaxLabel, kMaxLabel);
    } else if (mate_at != first.npos && parseInt(first, mate_at + kMate.size(), score)) {
      score = score > 0 ? kMaxLabel : -kMaxLabel;
    } else {
      continue;
    }
    const std::string_view moves = first.substr(line_at + kLine.size());
    best = {depth, score, moves.substr(0, moves.find_first_of(" \""))};
  }
  return best;
}

// The engine only evaluates positions once the captures are resolved, so positions
// in check or whose best move is a capture or promotion would teach it noise.
bool isQuiet(const Position& position, std::string_view move) {
  if (move.size() != 4 || position.inCheck(position.side_to_move())) return false;
  const int from = (move[1] - '1') * 8 + (move[0] - 'a');
  const int to = (move[3] - '1') * 8 + (move[2] - 'a');
  if (from < 0 || from > 63 || to < 0 || to > 63) return false;
  const Piece moving = position.piece_on(static_cast<Square>(from));
  const Piece target = position.piece_on(static_cast<Square>(to));
  if (moving == Piece::None) return false;
  // Castling is written as the king taking its own rook.
  if (target != Piece::None && color_of(target) != color_of(moving)) return false;
  const bool en_passant =
      piece_type_of(moving) == PieceType::Pawn && target == Piece::None && move[0] != move[2];
  return !en_passant;
}

std::uint64_t mix(std::uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

std::uint64_t hashOf(const Record& record) {
  std::uint64_t words[4];
  std::memcpy(words, &record, sizeof(record));
  std::uint64_t hash = 0x9e3779b97f4a7c15ULL;
  for (std::uint64_t word : words) hash = mix(hash ^ word);
  return hash;
}

struct Bucket {
  std::mutex mutex;
  std::ofstream file;
};

std::string bucketPath(const std::string& out, int index) {
  return out + ".part" + std::to_string(index);
}

}  // namespace

int main(int argc, char** argv) {
  std::string dataset_path;
  std::string out_path = "nnue_data.bin";
  int min_depth = 0;
  std::uint64_t max_lines = 0;
  int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const char* value = i + 1 < argc ? argv[i + 1] : nullptr;
    if (arg == "--dataset" && value) dataset_path = value;
    else if (arg == "--out" && value) out_path = value;
    else if (arg == "--min-depth" && value) min_depth = std::atoi(value);
    else if (arg == "--max-lines" && value) max_lines = std::strtoull(value, nullptr, 10);
    else if (arg == "--threads" && value) threads = std::max(1, std::atoi(value));
    else {
      dataset_path.clear();
      break;
    }
    ++i;
  }
  if (dataset_path.empty()) {
    std::cerr << "Usage: nnue_sample --dataset <lichess_db_eval.jsonl> [--out nnue_data.bin]\n"
                 "                   [--min-depth N] [--max-lines N] [--threads N]\n";
    return 1;
  }

  std::ifstream dataset(dataset_path, std::ios::binary);
  if (!dataset) {
    std::cerr << "Cannot open " << dataset_path << "\n";
    return 1;
  }

  // Pass 1: spread the records over buckets by hash.
  std::vector<Bucket> buckets(kBuckets);
  for (int i = 0; i < kBuckets; ++i) {
    buckets[i].file.open(bucketPath(out_path, i), std::ios::binary);
    if (!buckets[i].file) {
      std::cerr << "Cannot write " << bucketPath(out_path, i) << "\n";
      return 1;
    }
  }
  Position warm_up;  // Builds the lookup tables before the threads start.
  std::mutex read_mutex;
  std::string carry;  // The unfinished last line of the previous block.
  std::uint64_t lines_read = 0;
  bool done = false;
  std::atomic<std::uint64_t> kept{0};

  const auto next_block = [&](std::string& block) {
    std::lock_guard<std::mutex> lock(read_mutex);
    if (done) return false;
    block = std::move(carry);
    carry.clear();
    const std::size_t old_size = block.size();
    block.resize(old_size + kBlockBytes);
    dataset.read(block.data() + old_size, static_cast<std::streamsize>(kBlockBytes));
    block.resize(old_size + static_cast<std::size_t>(dataset.gcount()));
    if (!dataset) {
      done = true;
    } else {
      const std::size_t end = block.rfind('\n') + 1;  // 0 if there is none
      carry = block.substr(end);
      block.resize(end);
    }
    const std::uint64_t before = lines_read;
    const std::uint64_t in_block =
        static_cast<std::uint64_t>(std::count(block.begin(), block.end(), '\n'));
    if (max_lines && before + in_block >= max_lines) {
      std::size_t end = 0;
      for (std::uint64_t n = before; n < max_lines; ++n) end = block.find('\n', end) + 1;
      block.resize(end);
      done = true;
      lines_read = max_lines;
    } else {
      lines_read += in_block;
    }
    if (lines_read / 10000000 != before / 10000000) {
      std::cout << lines_read / 1000000 << "M lines, " << kept / 1000000 << "M kept" << std::endl;
    }
    return true;
  };

  const auto work = [&] {
    std::string block;
    Position position;
    std::vector<std::vector<Record>> local(kBuckets);
    while (next_block(block)) {
      std::string_view rest = block;
      while (!rest.empty()) {
        const std::size_t end = rest.find('\n');
        const std::string_view line = rest.substr(0, end);
        rest = end == rest.npos ? std::string_view{} : rest.substr(end + 1);

        constexpr std::string_view kFen = "\"fen\":\"";
        const std::size_t fen_at = line.find(kFen);
        if (fen_at == line.npos) continue;
        const std::string_view fen_rest = line.substr(fen_at + kFen.size());
        const Best best = deepestEval(line);
        if (best.depth < min_depth) continue;
        if (!position.setFromFEN(std::string(fen_rest.substr(0, fen_rest.find('"'))))) continue;
        if (popcount(position.occ_all()) > 32 || !isQuiet(position, best.move)) continue;

        const int score = position.side_to_move() == Color::White ? best.score : -best.score;
        const Record record = makeRecord(position, score);
        local[hashOf(record) % kBuckets].push_back(record);
        ++kept;
      }
      for (int i = 0; i < kBuckets; ++i) {
        std::lock_guard<std::mutex> lock(buckets[i].mutex);
        buckets[i].file.write(reinterpret_cast<const char*>(local[i].data()),
                              static_cast<std::streamsize>(local[i].size() * sizeof(Record)));
        local[i].clear();
      }
    }
  };
  std::vector<std::thread> workers;
  for (int i = 0; i < threads; ++i) workers.emplace_back(work);
  for (std::thread& worker : workers) worker.join();

  // Pass 2: put each bucket in hash order, which is as good as random, drop exact
  // duplicates and join them up.
  std::ofstream out(out_path, std::ios::binary);
  std::uint64_t written = 0;
  bool ok = static_cast<bool>(out);
  for (int i = 0; i < kBuckets; ++i) {
    buckets[i].file.close();
    ok = ok && buckets[i].file;
    const std::string path = bucketPath(out_path, i);
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::size_t count = static_cast<std::size_t>(in.tellg()) / sizeof(Record);
    std::vector<Record> records(count);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(records.data()),
            static_cast<std::streamsize>(count * sizeof(Record)));
    ok = ok && in;

    std::vector<std::pair<std::uint64_t, std::uint32_t>> order(count);
    for (std::size_t n = 0; n < count; ++n) {
      order[n] = {hashOf(records[n]), static_cast<std::uint32_t>(n)};
    }
    std::sort(order.begin(), order.end());
    std::vector<Record> sorted;
    sorted.reserve(count);
    for (std::size_t n = 0; n < count; ++n) {
      if (n == 0 || order[n].first != order[n - 1].first) sorted.push_back(records[order[n].second]);
    }
    out.write(reinterpret_cast<const char*>(sorted.data()),
              static_cast<std::streamsize>(sorted.size() * sizeof(Record)));
    written += sorted.size();
    in.close();
    std::remove(path.c_str());
  }
  out.close();
  if (!ok || !out) {
    std::cerr << "Reading or writing the records failed (disk full?)\n";
    return 1;
  }
  std::cout << "Wrote " << written << " records from " << lines_read << " lines to " << out_path
            << "\n";
  return 0;
}
