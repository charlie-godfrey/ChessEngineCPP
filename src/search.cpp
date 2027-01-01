#include "search.h"

#include "attacks.h"
#include "evaluate.h"
#include "magic.h"
#include "makemove.h"
#include "movegen.h"
#include "prefetch.h"
#include "time_manager.h"
#include "zobrist.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <thread>
#include <utility>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace aurora {

namespace {

constexpr int kPieceValues[] = {100, 320, 330, 500, 900, 20000};

constexpr int piece_value(PieceType type) { return kPieceValues[static_cast<int>(type)]; }

// Mate scores count from the root in the search but from the node in the table,
// so that one entry is right for every path that reaches it.
int score_from_tt(int score, int ply) {
  if (score >= kMateThreshold) return score - ply;
  if (score <= -kMateThreshold) return score + ply;
  return score;
}

int score_to_tt(int score, int ply) {
  if (score >= kMateThreshold) return score + ply;
  if (score <= -kMateThreshold) return score - ply;
  return score;
}

bool is_capture(Move move) { return captured_piece(move) != Piece::None; }

// Captures and queen promotions are ordered together, ahead of quiet moves.
bool is_tactical(Move move) {
  return is_capture(move) || promotion_piece(move) == PieceType::Queen;
}

int mvv_lva(Move move) {
  if (!is_capture(move)) return 0;
  return piece_value(piece_type_of(captured_piece(move))) * 100 -
         piece_value(piece_type_of(moved_piece(move)));
}

// Swaps the best remaining move to position i. Cheaper than a full sort because
// most nodes cut off after a move or two.
template <typename ScoredMove>
void pick_best(ScoredMove* moves, int count, int i) {
  int best = i;
  int j = i + 1;
#if defined(__AVX2__)
  static_assert(sizeof(ScoredMove) == 8 && offsetof(ScoredMove, score) == 4);
  if (count - i >= 8) {
    // The highest score first, then the first move that has it.
    const auto at = [&](int k) {
      return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(moves + k));
    };
    const int last = count - 4;  // The last vector may overlap the one before it.
    __m256i high = at(last);
    for (int k = i; k < last; k += 4) high = _mm256_max_epi32(high, at(k));
    alignas(32) int lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), high);
    const int top = std::max(std::max(lanes[1], lanes[3]), std::max(lanes[5], lanes[7]));
    const __m256i wanted = _mm256_set1_epi32(top);
    for (int k = i;; k += 4) {
      const int from = std::min(k, last);
      const int hits =
          _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(at(from), wanted))) & 0xAA;
      if (hits != 0) {
        best = from + std::countr_zero(static_cast<unsigned>(hits)) / 2;
        break;
      }
    }
    j = count;
  }
#elif defined(__aarch64__) && defined(__ARM_NEON)
  static_assert(sizeof(ScoredMove) == 8 && offsetof(ScoredMove, score) == 4);
  if (count - i >= 8) {  // As above.
    const auto scores = [&](int k) {
      const int32x4_t a = vreinterpretq_s32_u8(vld1q_u8(reinterpret_cast<const std::uint8_t*>(moves + k)));
      const int32x4_t b = vreinterpretq_s32_u8(vld1q_u8(reinterpret_cast<const std::uint8_t*>(moves + k + 2)));
      return vuzp2q_s32(a, b);
    };
    const int last = count - 4;
    int32x4_t high = scores(last);
    for (int k = i; k < last; k += 4) high = vmaxq_s32(high, scores(k));
    const int32x4_t wanted = vdupq_n_s32(vmaxvq_s32(high));
    for (int k = i;; k += 4) {
      const int from = std::min(k, last);
      const std::uint64_t hits =
          vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(vceqq_s32(scores(from), wanted))), 0);
      if (hits != 0) {
        best = from + std::countr_zero(hits) / 16;
        break;
      }
    }
    j = count;
  }
#endif
  for (; j < count; ++j) {
    if (moves[j].score > moves[best].score) best = j;
  }
  std::swap(moves[i], moves[best]);
}

}  // namespace

Search::Search() : Search(std::make_shared<TranspositionTable>()) {}

Search::Search(std::shared_ptr<TranspositionTable> tt)
    : continuation_(12), pawn_history_(kPawnHistorySize), correction_(5), tt_(std::move(tt)) {
  tt_->setReplaceMargin(params_.tt_replace);
  buildLmrTable();
}

Search::~Search() = default;

void Search::setParams(const SearchParams& params) {
  params_ = params;
  tt_->setReplaceMargin(params.tt_replace);
  buildLmrTable();
  for (auto& helper : helpers_) helper->setParams(params);
}

void Search::setContempt(int centipawns) {
  if (centipawns == contempt_) return;
  contempt_ = centipawns;
  for (auto& helper : helpers_) helper->contempt_ = centipawns;
  clear();  // Scores found with the old value are not comparable.
}

void Search::setThreads(int count) {
  helpers_.resize(static_cast<std::size_t>(std::max(1, count) - 1));
  for (auto& helper : helpers_) {
    if (!helper) {
      helper.reset(new Search(tt_));
      helper->setParams(params_);
      helper->contempt_ = contempt_;
    }
  }
}

std::uint64_t Search::nodesSearched() const {
  std::uint64_t total = nodes_searched_.load(std::memory_order_relaxed);
  for (const auto& helper : helpers_) total += helper->nodesSearched();
  return total;
}

void Search::buildLmrTable() {
  for (int d = 1; d < kLmrMaxDepth; ++d) {
    for (int m = 1; m < kLmrMaxMoves; ++m) {
      lmr_table_[d][m] =
          static_cast<int>(1024 * (params_.lmr_base / 100.0 +
                                   std::log(d) * std::log(m) * 100.0 / params_.lmr_divisor));
    }
  }
}

void Search::clear() {
  tt_->clear();
  clearHistories();
  for (auto& helper : helpers_) helper->clearHistories();
}

void Search::clearHistories() {
  eval_cache_.clear();
  history_ = {};
  capture_history_ = {};
  std::fill(continuation_.begin(), continuation_.end(), std::array<PieceTo, 64>{});
  std::fill(pawn_history_.begin(), pawn_history_.end(), PieceTo{});
  std::fill(correction_.begin(), correction_.end(), CorrectionTable{});
  continuation_correction_ = {};
  last_score_valid_ = false;
}

void Search::startNewSearch() {
  // Keep half of what the last search learned about each move.
  for (auto& side : history_) {
    for (auto& threat : side) {
      for (auto& v : threat) v /= 2;
    }
  }
  for (auto& squares : capture_history_) {
    for (auto& victims : squares) {
      for (auto& v : victims) v /= 2;
    }
  }
  nodes_searched_ = 0;
  next_clock_check_ = 1024;
  aborted_ = false;
  stack_ = {};
  root_effort_ = {};
}

namespace {
// Moves an entry towards +-limit, more slowly the closer it already is.
template <typename Entry>
void nudge(Entry& entry, int bonus, int limit) {
  bonus = std::clamp(bonus, -limit, limit);
  entry = static_cast<Entry>(entry + bonus - entry * std::abs(bonus) / limit);
}
constexpr int kHistoryLimit = 8192;
}  // namespace

int Search::threatIndex(Move move, int ply) const {
  const Bitboard threats = stack_[ply].threats;
  return 2 * ((threats >> square_index(from_square(move))) & 1) +
         ((threats >> square_index(to_square(move))) & 1);
}

void Search::updateQuietHistories(Color color, Move move, int bonus, int ply) {
  nudge(history_[static_cast<int>(color)][threatIndex(move, ply)]
                [square_index(from_square(move)) * 64 + square_index(to_square(move))],
        bonus, kHistoryLimit);
  nudge(pawn_history_[stack_[ply].pawn_slot][static_cast<int>(moved_piece(move))]
                     [square_index(to_square(move))],
        bonus, kHistoryLimit);
  updateContinuation(move, bonus, ply);
}

void Search::updateContinuation(Move move, int bonus, int ply) {
  std::int16_t* entries[3];
  int count = 0;
  int sum = 0;
  for (int back : {1, 2, 4}) {
    if (back > ply) break;
    const Move earlier = stack_[ply - back].move;
    if (earlier == kNullMove) continue;
    std::int16_t& entry =
        continuation_[static_cast<int>(moved_piece(earlier))][square_index(to_square(earlier))]
                     [static_cast<int>(moved_piece(move))][square_index(to_square(move))];
    entries[count++] = &entry;
    sum += entry;
  }
  for (int i = 0; i < count; ++i) {
    std::int16_t& entry = *entries[i];
    if (params_.cont_base == 0) {
      nudge(entry, bonus, kHistoryLimit);
      continue;
    }
    // The sum is what the search uses, so it decides how much is left to learn. The entry
    // can then pass the limit.
    const int step = std::clamp(bonus, -kHistoryLimit, kHistoryLimit);
    const int base = entry + (sum - entry) * params_.cont_base / 1024;
    entry = static_cast<std::int16_t>(std::clamp(
        entry + step - base * std::abs(step) / kHistoryLimit, -kHistoryLimit, kHistoryLimit));
  }
}

int Search::quietHistory(Color color, Move move, int ply) const {
  int total = history_[static_cast<int>(color)][threatIndex(move, ply)]
                      [square_index(from_square(move)) * 64 + square_index(to_square(move))];
  total += pawn_history_[stack_[ply].pawn_slot][static_cast<int>(moved_piece(move))]
                        [square_index(to_square(move))];
  for (int back : {1, 2, 4}) {
    if (back > ply) break;
    const Move earlier = stack_[ply - back].move;
    if (earlier == kNullMove) continue;
    total += continuation_[static_cast<int>(moved_piece(earlier))]
                          [square_index(to_square(earlier))][static_cast<int>(moved_piece(move))]
                          [square_index(to_square(move))];
  }
  return total;
}

std::array<std::size_t, 5> Search::correctionSlots(const Position& position) const {
  const auto mix = [](std::uint64_t hash, Bitboard pieces) {
    hash = (hash ^ pieces) * 0x9e3779b97f4a7c15ULL;
    return hash ^ (hash >> 32);
  };
  std::array<std::uint64_t, 5> hash{};
  for (int c = 0; c < 2; ++c) {
    const Color color = static_cast<Color>(c);
    hash[0] = mix(hash[0], position.pieces(color, PieceType::Pawn));
    for (PieceType type : {PieceType::Knight, PieceType::Bishop, PieceType::Rook,
                           PieceType::Queen, PieceType::King}) {
      hash[1 + c] = mix(hash[1 + c], position.pieces(color, type));
    }
    for (PieceType type : {PieceType::Knight, PieceType::Bishop, PieceType::King}) {
      hash[3] = mix(hash[3], position.pieces(color, type));
    }
    for (PieceType type : {PieceType::Rook, PieceType::Queen, PieceType::King}) {
      hash[4] = mix(hash[4], position.pieces(color, type));
    }
  }
  std::array<std::size_t, 5> slots{};
  for (int i = 0; i < 5; ++i) slots[i] = hash[i] % kCorrectionSize;
  return slots;
}

// The evaluation from the side to move's view, before any correction.
int Search::rawEvaluation(const Position& position) {
  const auto evaluate_now = [&] {
    const int score = evaluate(position);
    return position.side_to_move() == Color::White ? score : -score;
  };
  if (!nnue::enabled()) return evaluate_now();  // The other evaluation is not kept.
  int score = eval_cache_.find(position.key());
  if (score == EvalCache::kMiss) {
    // corrected() reads these next; they arrive while the network runs.
    const auto slots = correctionSlots(position);
    const int stm = static_cast<int>(position.side_to_move());
    for (std::size_t i = 0; i < slots.size(); ++i) prefetchLine(&correction_[i][stm][slots[i]]);
    score = evaluate_now();
    eval_cache_.store(position.key(), score);
  }
  return score;
}

int Search::evaluateCorrected(const Position& position, int ply) {
  return corrected(position, rawEvaluation(position), ply);
}

namespace {
constexpr int kFullMaterial = 8000;  // Both sides at the start, roughly.

int total_material(const Position& position) {
  int total = 0;
  for (PieceType type : {PieceType::Pawn, PieceType::Knight, PieceType::Bishop, PieceType::Rook,
                         PieceType::Queen}) {
    total += piece_value(type) * popcount(position.pieces(Color::White, type) |
                                          position.pieces(Color::Black, type));
  }
  return total;
}

// A side with only its king left against a queen, a rook, or two pieces that can force
// mate has lost. The network hardly saw such positions in training and scores them below
// the pawns that became the queen, so they get a score of their own: higher as the lone
// king nears the edge and the winning king nears it. 0 for every other position.
int won_against_lone_king(const Position& position) {
  const Color us = position.side_to_move();
  const Color loser = popcount(position.occ(us)) == 1 ? us : opposite(us);
  if (popcount(position.occ(loser)) != 1) return 0;
  const Color winner = opposite(loser);

  constexpr Bitboard kDarkSquares = 0xAA55AA55AA55AA55ull;
  const Bitboard bishops = position.pieces(winner, PieceType::Bishop);
  const bool can_mate = position.pieces(winner, PieceType::Queen) != 0 ||
                        position.pieces(winner, PieceType::Rook) != 0 ||
                        (bishops != 0 && position.pieces(winner, PieceType::Knight) != 0) ||
                        ((bishops & kDarkSquares) != 0 && (bishops & ~kDarkSquares) != 0);
  if (!can_mate) return 0;

  const int lost_king = square_index(position.king_square(loser));
  const int king = square_index(position.king_square(winner));
  const auto from_centre = [](int line) { return line > 3 ? line - 4 : 3 - line; };
  const int edge = from_centre(lost_king & 7) + from_centre(lost_king >> 3);
  const int distance = std::max(std::abs((lost_king & 7) - (king & 7)),
                                std::abs((lost_king >> 3) - (king >> 3)));
  const int score = 3000 + total_material(position) + 40 * edge + 20 * (7 - distance);
  return winner == us ? score : -score;
}

// Rook pawns on one file, perhaps with bishops that never reach the square they promote
// on, cannot win once the lone king is on that corner or next to it. Material alone does
// not show it, and the network calls most of these endings won.
bool is_corner_draw(const Position& position) {
  const Color loser = popcount(position.occ(Color::White)) == 1 ? Color::White : Color::Black;
  if (popcount(position.occ(loser)) != 1) return false;
  const Color winner = opposite(loser);
  const Bitboard pawns = position.pieces(winner, PieceType::Pawn);
  const Bitboard bishops = position.pieces(winner, PieceType::Bishop);
  if (pawns == 0 || popcount(position.occ(winner)) != popcount(pawns | bishops) + 1) return false;

  constexpr Bitboard kFileA = 0x0101010101010101ull;
  constexpr Bitboard kDarkSquares = 0xAA55AA55AA55AA55ull;
  const bool on_a = (pawns & ~kFileA) == 0;
  if (!on_a && (pawns & ~(kFileA << 7)) != 0) return false;
  const int corner = (on_a ? 0 : 7) + (winner == Color::White ? 56 : 0);
  const bool dark_corner = (kDarkSquares >> corner & 1) != 0;
  if ((bishops & (dark_corner ? kDarkSquares : ~kDarkSquares)) != 0) return false;

  const int king = square_index(position.king_square(loser));
  return std::abs((king & 7) - (corner & 7)) <= 1 && std::abs((king >> 3) - (corner >> 3)) <= 1;
}
}  // namespace

// The static evaluation: the network's, scaled by the material left, leaning towards
// the side that is ahead, corrected by how far off it has been in similar positions,
// then drawn towards the score of a draw as the fifty-move limit nears.
int Search::corrected(const Position& position, int raw, int ply, int* correction) const {
  const auto slots = correctionSlots(position);
  const int stm = static_cast<int>(position.side_to_move());
  const int weights[5] = {params_.correction_weight, params_.correction_weight,
                          params_.correction_weight, params_.correction_minor,
                          params_.correction_major};
  int total = 0;
  for (std::size_t i = 0; i < slots.size(); ++i) total += correction_[i][stm][slots[i]] * weights[i];
  if (ply >= 1 && stack_[ply - 1].move != kNullMove) {
    const Move previous = stack_[ply - 1].move;
    total += continuation_correction_[stm][static_cast<int>(moved_piece(previous))]
                                     [square_index(to_square(previous))] *
             params_.correction_continuation;
  }
  int value = raw + total / kCorrectionMax;
  if (correction) *correction = total / kCorrectionMax;
  if (params_.material_scale != 0 || optimism_[stm] != 0) {
    const int material = std::min(total_material(position), kFullMaterial);
    value += raw * params_.material_scale / 1024 * (2 * material - kFullMaterial) / kFullMaterial +
             optimism_[stm] * material / kFullMaterial;
  }
  if (const int won = won_against_lone_king(position); won != 0) value = won;
  const int fifty = params_.fifty_scale;
  if (fifty > 0) {
    const int draw = drawScore(position);
    value = draw + (value - draw) * std::max(0, fifty - position.halfmove_clock()) / fifty;
  }
  return std::clamp(value, -kMateThreshold + 1, kMateThreshold - 1);
}

void Search::updateCorrection(const Position& position, int difference, int depth, int ply) {
  const auto slots = correctionSlots(position);
  const int stm = static_cast<int>(position.side_to_move());
  const int bonus =
      std::clamp(difference * depth / 8, -kCorrectionMax / 4, kCorrectionMax / 4);
  for (std::size_t i = 0; i < slots.size(); ++i) {
    nudge(correction_[i][stm][slots[i]], bonus, kCorrectionMax);
  }
  if (ply >= 1 && stack_[ply - 1].move != kNullMove) {
    const Move previous = stack_[ply - 1].move;
    nudge(continuation_correction_[stm][static_cast<int>(moved_piece(previous))]
                                  [square_index(to_square(previous))],
          bonus, kCorrectionMax);
  }
}

void Search::updateCaptureHistory(Move move, int depth, bool good) {
  std::int16_t& entry = captureHistory(move);
  const int bonus = std::min(params_.history_bonus * depth, params_.history_bonus_max);
  nudge(entry, good ? bonus : -bonus, kHistoryLimit);
}

void Search::updateCutoffTables(Color color, Move move, int depth, int ply) {
  if (is_capture(move)) {
    updateCaptureHistory(move, depth, true);
    return;
  }
  if (is_tactical(move)) {
    return;  // Queen promotions are never ordered by the quiet tables.
  }
  updateQuietHistories(color, move,
                       std::min(params_.history_bonus * depth, params_.history_bonus_max), ply);
}

void Search::makeMove(Position& position, Move move, Undo& undo) {
  key_history_.push_back(position.key());
  doMove(position, move, undo);
  tt_->prefetch(position.key());
  eval_cache_.prefetch(position.key());
}

void Search::unmakeMove(Position& position, Move move, const Undo& undo) {
  undoMove(position, move, undo);
  key_history_.pop_back();
}

int Search::elapsedMs() const {
  const Clock::duration start(clock_start_.load());
  return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                              Clock::now().time_since_epoch() - start).count());
}

// Looks at the clock about every 1024 nodes.
bool Search::outOfTime(std::uint64_t nodes) {
  if (hard_time_ms_ <= 0 || nodes < next_clock_check_) return false;
  next_clock_check_ = nodes + 1024;
  return !pondering_ && elapsedMs() >= hard_time_ms_;
}

// Called once at every node, including quiescence nodes.
bool Search::shouldAbort() {
  const std::uint64_t nodes = countNode();
  if (aborted_) return true;
  if (stop_requested_.load(std::memory_order_relaxed) ||
      (max_nodes_ > 0 && nodes >= max_nodes_) ||
      outOfTime(nodes)) {
    aborted_ = true;
  }
  return aborted_;
}

// A position that already occurred in the line being searched is scored as a
// draw at once: whoever wanted to could repeat it again. Positions from the game
// itself need the full three occurrences.
bool Search::isRepetition(const Position& position, int ply) const {
  const int available = static_cast<int>(key_history_.size());
  // Captures, pawn moves and null moves cannot be crossed by a repetition.
  const int limit =
      std::min({position.halfmove_clock(), position.plies_since_null(), available});
  int earlier = 0;
  for (int back = 4; back <= limit; back += 2) {
    if (key_history_[available - back] == position.key()) {
      if (back <= ply || ++earlier == 2) {
        return true;
      }
    }
  }
  return false;
}

namespace {
// Every reversible move of a piece between two squares, by the key change it
// makes, for finding a repetition one move ahead (Marcel van Kervinck's method).
struct CuckooTable {
  std::array<ZobristKey, 8192> keys{};
  std::array<std::uint16_t, 8192> moves{};  // from | to << 6; 0 = empty

  static unsigned h1(ZobristKey key) { return static_cast<unsigned>(key & 0x1fff); }
  static unsigned h2(ZobristKey key) { return static_cast<unsigned>((key >> 16) & 0x1fff); }

  CuckooTable() {
    for (int c = 0; c < 2; ++c) {
      for (PieceType type : {PieceType::Knight, PieceType::Bishop, PieceType::Rook,
                             PieceType::Queen, PieceType::King}) {
        const int t = static_cast<int>(type);
        for (int s1 = 0; s1 < 64; ++s1) {
          Bitboard reach = 0;
          if (type == PieceType::Knight) reach = attacks::KnightAtt[s1];
          if (type == PieceType::King) reach = attacks::KingAtt[s1];
          if (type == PieceType::Bishop || type == PieceType::Queen) reach |= magic::bishopAttacks(s1, 0);
          if (type == PieceType::Rook || type == PieceType::Queen) reach |= magic::rookAttacks(s1, 0);
          for (int s2 = s1 + 1; s2 < 64; ++s2) {
            if (!((reach >> s2) & 1)) continue;
            ZobristKey key = zobrist::piece[c][t][s1] ^ zobrist::piece[c][t][s2] ^ zobrist::side;
            std::uint16_t move = static_cast<std::uint16_t>(s1 | s2 << 6);
            unsigned i = h1(key);
            while (true) {
              std::swap(keys[i], key);
              std::swap(moves[i], move);
              if (move == 0) break;
              i = i == h1(key) ? h2(key) : h1(key);
            }
          }
        }
      }
    }
  }
};

const CuckooTable& cuckoo() {
  static const CuckooTable table;
  return table;
}
}  // namespace

bool Search::hasUpcomingRepetition(const Position& position, int ply) const {
  const int available = static_cast<int>(key_history_.size());
  const int end = std::min({position.halfmove_clock(), position.plies_since_null(), available});
  if (end < 3) return false;
  const CuckooTable& table = cuckoo();
  const ZobristKey key = position.key();
  const Bitboard occupied = position.occ_all();
  for (int i = 3; i <= end; i += 2) {
    const ZobristKey move_key = key ^ key_history_[available - i];
    unsigned j = CuckooTable::h1(move_key);
    if (table.keys[j] != move_key) {
      j = CuckooTable::h2(move_key);
      if (table.keys[j] != move_key) continue;
    }
    const int s1 = table.moves[j] & 63;
    const int s2 = table.moves[j] >> 6;
    if (BetweenBB[s1][s2] & occupied) continue;
    // Only a repetition inside the searched line, and only by a piece of ours.
    if (ply <= i) continue;
    const Piece piece = position.piece_on(static_cast<Square>(
        position.piece_on(static_cast<Square>(s1)) == Piece::None ? s2 : s1));
    if (piece != Piece::None && color_of(piece) == position.side_to_move()) return true;
  }
  return false;
}

Bitboard Search::attackedBy(const Position& position, Color color) const {
  using namespace attacks;
  const Bitboard occupied = position.occ_all();
  Bitboard attacked = 0;
  Bitboard bb = position.pieces(color, PieceType::Pawn);
  while (bb) attacked |= PawnAtt[static_cast<int>(color)][pop_lsb(bb)];
  bb = position.pieces(color, PieceType::Knight);
  while (bb) attacked |= KnightAtt[pop_lsb(bb)];
  bb = position.pieces(color, PieceType::Bishop) | position.pieces(color, PieceType::Queen);
  while (bb) attacked |= magic::bishopAttacks(pop_lsb(bb), occupied);
  bb = position.pieces(color, PieceType::Rook) | position.pieces(color, PieceType::Queen);
  while (bb) attacked |= magic::rookAttacks(pop_lsb(bb), occupied);
  attacked |= KingAtt[lsb_index(position.pieces(color, PieceType::King))];
  return attacked;
}

Bitboard Search::allAttackers(const Position& position, int sq, Bitboard occ) const {
  using namespace attacks;
  Bitboard att = 0;
  att |= PawnAtt[0][sq] & position.pieces(Color::Black, PieceType::Pawn);
  att |= PawnAtt[1][sq] & position.pieces(Color::White, PieceType::Pawn);
  att |= KnightAtt[sq] & (position.pieces(Color::White, PieceType::Knight) |
                           position.pieces(Color::Black, PieceType::Knight));
  att |= KingAtt[sq] & (position.pieces(Color::White, PieceType::King) |
                         position.pieces(Color::Black, PieceType::King));
  att |= magic::bishopAttacks(sq, occ) &
         (position.pieces(Color::White, PieceType::Bishop) |
          position.pieces(Color::Black, PieceType::Bishop) |
          position.pieces(Color::White, PieceType::Queen) |
          position.pieces(Color::Black, PieceType::Queen));
  att |= magic::rookAttacks(sq, occ) &
         (position.pieces(Color::White, PieceType::Rook) |
          position.pieces(Color::Black, PieceType::Rook) |
          position.pieces(Color::White, PieceType::Queen) |
          position.pieces(Color::Black, PieceType::Queen));
  return att & occ;
}

Bitboard Search::pinnedAwayFrom(const Position& position, Color color, int to,
                                Bitboard occ) const {
  const int c = static_cast<int>(color);
  const int king = square_index(position.king_square(color));
  if (pins_.key != position.key()) {
    pins_.key = position.key();
    pins_.known = {};
  }
  if (!pins_.known[c]) {
    pins_.known[c] = true;
    pins_.pinners[c] = 0;
    const Color them = opposite(color);
    const Bitboard queens = position.pieces(them, PieceType::Queen);
    Bitboard sliders =
        (magic::RookRays[king] & (position.pieces(them, PieceType::Rook) | queens)) |
        (magic::BishopRays[king] & (position.pieces(them, PieceType::Bishop) | queens));
    while (sliders) {
      const int slider = pop_lsb(sliders);
      const Bitboard between = BetweenBB[king][slider] & position.occ_all();
      if (popcount(between) == 1 && (between & position.occ(color))) {
        pins_.pinners[c] |= Bitboard{1} << slider;
      }
    }
  }
  Bitboard pinned = 0;
  Bitboard pinners = pins_.pinners[c] & occ;  // A pinner that has captured pins no more.
  while (pinners) {
    const int slider = pop_lsb(pinners);
    const Bitboard line = BetweenBB[king][slider];
    if (slider != to && !(line >> to & 1)) pinned |= line & position.occ(color);
  }
  return pinned;
}

int Search::see(const Position& position, Square from, Square to, bool quiet_too) const {
  const Piece attacker = position.piece_on(from);
  if (attacker == Piece::None) return 0;
  Piece target = position.piece_on(to);
  Bitboard occ = position.occ_all();
  // A pawn that changes file without a piece to take there takes en passant.
  if (target == Piece::None && piece_type_of(attacker) == PieceType::Pawn &&
      file_of(from) != file_of(to)) {
    target = make_piece(opposite(color_of(attacker)), PieceType::Pawn);
    occ ^= square_bb(ep_captured_square(color_of(attacker), to));
  }
  if (target == Piece::None && !quiet_too) return 0;

  const int sq = square_index(to);
  int gain[32];
  int d = 0;
  Bitboard from_bb = square_bb(from);
  Color stm = color_of(attacker);

  gain[d] = target == Piece::None ? 0 : piece_value(piece_type_of(target));
  PieceType current_pt = piece_type_of(attacker);
  Bitboard attackers = 0;

  do {
    d++;
    gain[d] = piece_value(current_pt) - gain[d - 1];

    if (std::max(-gain[d - 1], gain[d]) < 0) break;

    occ ^= from_bb;
    stm = opposite(stm);

    // Every attacker once, then only those a capture uncovers behind the piece that made it.
    if (d == 1) {
      attackers = allAttackers(position, sq, occ);
    } else {
      const auto both = [&](PieceType type) {
        return position.pieces(Color::White, type) | position.pieces(Color::Black, type);
      };
      const bool both_ways = current_pt == PieceType::King || current_pt == PieceType::Queen;
      if (both_ways || current_pt == PieceType::Pawn || current_pt == PieceType::Bishop) {
        attackers |= magic::bishopAttacks(sq, occ) & (both(PieceType::Bishop) | both(PieceType::Queen));
      }
      if (both_ways || current_pt == PieceType::Rook) {
        attackers |= magic::rookAttacks(sq, occ) & (both(PieceType::Rook) | both(PieceType::Queen));
      }
      attackers &= occ;
    }
    Bitboard stm_att = attackers & position.occ(stm);
    if (stm_att && params_.see_pins) stm_att &= ~pinnedAwayFrom(position, stm, sq, occ);
    if (!stm_att) break;

    // Pick least valuable attacker
    from_bb = 0;
    for (int pt = 0; pt < 6; ++pt) {
      from_bb = stm_att & position.pieces(stm, static_cast<PieceType>(pt));
      if (from_bb) {
        current_pt = static_cast<PieceType>(pt);
        from_bb = from_bb & (~from_bb + 1); // isolate LSB
        break;
      }
    }
  } while (from_bb);

  while (--d) {
    gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
  }

  return gain[0];
}

// Expected material result first, then most valuable victim, least valuable attacker.
int Search::scoreTactical(Move move, int see_score) {
  int material = see_score;
  if (promotion_piece(move) == PieceType::Queen) {
    material += piece_value(PieceType::Queen) - piece_value(PieceType::Pawn);
  }
  return material * 10000 + mvv_lva(move);
}

namespace {
int tt_score_q(const TTEntry& entry, int ply) { return score_from_tt(entry.score, ply); }
}  // namespace

int Search::quiescence(Position& position, int alpha, int beta, int ply) {
  if (shouldAbort()) {
    return 0;
  }
  if (position.hasInsufficientMaterial() || is_corner_draw(position)) {
    return drawScore(position);
  }

  const bool in_check = position.inCheck(position.side_to_move());
  if (ply >= kMaxPly - 1) {
    return in_check ? drawScore(position) : evaluateCorrected(position, ply);
  }

  constexpr int kQsearchDepth = -1;
  const ZobristKey key = position.key();
  TTEntry tt_entry;
  const bool tt_hit = !in_check && tt_->probe(key, tt_entry);
  if (tt_hit) {
    const int tt_score = score_from_tt(tt_entry.score, ply);
    if (tt_entry.bound == BoundType::Exact ||
        (tt_entry.bound == BoundType::Lower && tt_score >= beta) ||
        (tt_entry.bound == BoundType::Upper && tt_score <= alpha)) {
      return tt_score;
    }
  }
  int raw_eval = kNoEval;
  int futility_base = 0;

  const int original_alpha = alpha;
  int best_score = -kScoreInfinity;
  Move best_move = kNullMove;
  ScoredMove moves[MoveList::kCapacity];
  int count = 0;

  if (in_check) {
    // Standing pat is not an option, so every evasion has to be looked at.
    MoveList evasions;
    generateLegalMoves(position, evasions);
    if (evasions.empty()) {
      return -kScoreMate + ply;
    }
    const bool by_history = params_.q_evasion_history != 0;
    if (by_history) {
      findThreats(position, ply);
      findPawnSlot(position, ply);
    }
    for (std::size_t i = 0; i < evasions.size(); ++i) {
      const Move move = evasions[i];
      const int score = is_capture(move) ? mvv_lva(move) + 1000000
                        : by_history     ? quietHistory(position.side_to_move(), move, ply)
                                         : 0;
      moves[count++] = {move, score};
    }
  } else {
    raw_eval = tt_hit && tt_entry.eval != kNoEval ? tt_entry.eval : rawEvaluation(position);
    int stand_pat = corrected(position, raw_eval, ply);
    // A hash score is a better guess than the evaluation where its bound allows.
    if (params_.tt_eval && tt_hit && !isMateScore(tt_score_q(tt_entry, ply)) &&
        (tt_entry.bound == BoundType::Exact ||
         (tt_entry.bound == BoundType::Lower && tt_score_q(tt_entry, ply) > stand_pat) ||
         (tt_entry.bound == BoundType::Upper && tt_score_q(tt_entry, ply) < stand_pat))) {
      stand_pat = tt_score_q(tt_entry, ply);
    }
    if (stand_pat >= beta) {
      return stand_pat;
    }
    best_score = stand_pat;
    alpha = std::max(alpha, stand_pat);
    futility_base = stand_pat + params_.q_futility_margin;

    MoveList tactical;
    generateLegalTacticalMoves(position, tactical);
    for (std::size_t i = 0; i < tactical.size(); ++i) {
      const Move move = tactical[i];
      const bool promotes = promotion_piece(move) != PieceType::None;
      if (!promotes) {
        const int most = stand_pat + piece_value(piece_type_of(captured_piece(move))) +
                         params_.delta_margin;
        if (most < alpha) {
          // The score is stored as the most this position can be worth, so count this.
          best_score = std::max(best_score, most);
          continue;
        }
      }
      const int see_score = see(position, from_square(move), to_square(move));
      if (!promotes && see_score < -params_.q_see_margin) {
        continue;
      }
      moves[count++] = {move, scoreTactical(move, see_score)};
    }
  }

  CheckSquares checks;
  constexpr int kNoLimit = 8;  // The move limit's value for "off".
  for (int i = 0; i < count; ++i) {
    pick_best(moves, count, i);
    const Move move = moves[i].move;

    // Every reply to a check is searched: stopping after the first safe quiet one lost Elo.
    if (!in_check && promotion_piece(move) == PieceType::None) {
      // What the exchange wins, back out of scoreTactical().
      const int see_score = (moves[i].score - mvv_lva(move)) / 10000;
      const bool late = i >= params_.q_move_limit && params_.q_move_limit < kNoLimit;
      const bool hopeless = futility_base + see_score <= alpha && !isMateScore(alpha);
      const bool recapture = ply >= 1 && stack_[ply - 1].move != kNullMove &&
                             to_square(move) == to_square(stack_[ply - 1].move);
      if ((late || hopeless) && !recapture && !checks.givenBy(position, move)) {
        if (hopeless) best_score = std::max(best_score, futility_base + see_score);
        continue;
      }
    }

    Undo undo;
    stack_[ply].move = move;
    makeMove(position, move, undo);
    const int score = -quiescence(position, -beta, -alpha, ply + 1);
    unmakeMove(position, move, undo);
    if (aborted_) {
      return 0;
    }

    if (score > best_score) {
      best_score = score;
      if (score > alpha) {
        alpha = score;
        best_move = move;
        if (score >= beta) break;
      }
    }
  }

  if (!in_check) {
    const BoundType bound = best_score >= beta            ? BoundType::Lower
                            : best_score > original_alpha ? BoundType::Exact
                                                          : BoundType::Upper;
    tt_->store(key, best_move, score_to_tt(best_score, ply), kQsearchDepth, bound, raw_eval,
               tt_hit && tt_entry.pv);
  }
  return best_score;
}

// Hands out a node's legal moves one at a time, best first: the hash move, captures
// and queen promotions that do not lose material, quiet moves, and the captures
// that do lose material. Each kind is generated and scored only when it is reached,
// as most nodes cut off long before the end.
class Search::MovePicker {
 public:
  // The hash move must be legal, or kNullMove. At the root, `root_moves` is the list
  // to choose from.
  MovePicker(Search& search, const Position& position, int ply, Move hash_move,
             const std::vector<Move>* root_moves)
      : search_(search), position_(position), ply_(ply), hash_move_(hash_move),
        root_moves_(root_moves) {}

  // All captures and queen promotions, unordered.
  const MoveList& tactical() {
    if (!tactical_ready_) {
      tactical_ready_ = true;
      if (root_moves_) {
        for (const Move move : *root_moves_) {
          if (is_tactical(move)) tactical_.push(move);
        }
      } else {
        generateLegalNoisyMoves(position_, tactical_);
      }
    }
    return tactical_;
  }

  // The next move, or kNullMove after the last.
  Move next() {
    see_known_ = false;
    switch (stage_) {
      case Stage::Hash:
        stage_ = Stage::ScoreTactical;
        if (hash_move_ != kNullMove) return hash_move_;
        [[fallthrough]];

      case Stage::ScoreTactical:
        scoreTacticalMoves();
        stage_ = Stage::Tactical;
        [[fallthrough]];

      case Stage::Tactical:
        while (current_ < end_) {
          pick_best(moves_, end_, current_);
          const Move move = moves_[current_++].move;
          const int see_score = search_.see(position_, from_square(move), to_square(move));
          if (see_score < 0) {
            // Kept for the end, in the space of the moves already handed out.
            moves_[losing_++] = {move, see_score};
            continue;
          }
          // For a promotion without a capture see() does not look at the exchange here.
          see_known_ = is_capture(move);
          see_score_ = see_score;
          return move;
        }
        scoreQuietMoves();
        stage_ = Stage::Quiet;
        [[fallthrough]];

      case Stage::Quiet:
        if (current_ < end_) {
          pick_best(moves_, end_, current_);
          score_ = moves_[current_].score;
          if (search_.params_.check_bonus != 0) {
            score_ = (score_ >> 1) - (score_ & 1) * search_.params_.check_bonus;
          }
          return moves_[current_++].move;
        }
        stage_ = Stage::Losing;
        current_ = 0;
        [[fallthrough]];

      case Stage::Losing:
        if (current_ < losing_) {
          see_known_ = true;
          see_score_ = moves_[current_].score;
          return moves_[current_++].move;
        }
    }
    return kNullMove;
  }

  // The history score of the last move handed out, if it was a quiet one that is
  // not the hash move.
  int quietScore() const { return score_; }
  // see() of the last move handed out, worked out only if it is not known yet.
  int seeOf(Move move) const {
    return see_known_ ? see_score_
                      : search_.see(position_, from_square(move), to_square(move), true);
  }

 private:
  enum class Stage { Hash, ScoreTactical, Tactical, Quiet, Losing };

  void scoreTacticalMoves() {
    const MoveList& list = tactical();
    for (std::size_t i = 0; i < list.size(); ++i) {
      const Move move = list[i];
      if (move == hash_move_) continue;
      int score;
      if (is_capture(move)) {
        // By the piece taken, adjusted by how such captures have done.
        score = piece_value(piece_type_of(captured_piece(move))) * 160 -
                piece_value(piece_type_of(moved_piece(move))) +
                (promotion_piece(move) == PieceType::Queen ? 128000 : 0) +
                4 * search_.captureHistory(move);
      } else {
        score = scoreTactical(move, 0);
      }
      moves_[end_++] = {move, score};
    }
  }

  void scoreQuietMoves() {
    MoveList list;
    if (root_moves_) {
      for (const Move move : *root_moves_) {
        if (!is_tactical(move)) list.push(move);
      }
    } else {
      generateLegalQuietMoves(position_, list);
    }
    if (hash_move_ == kNullMove || is_tactical(hash_move_)) search_.findThreats(position_, ply_);
    const Color us = position_.side_to_move();
    current_ = end_ = losing_;
    // As quietHistory(), with the tables that are the same for every move found only once.
    static const PieceTo kNoHistory{};
    std::array<const PieceTo*, 4> tables = {
        &search_.pawn_history_[search_.stack_[ply_].pawn_slot], &kNoHistory, &kNoHistory,
        &kNoHistory};
    int found = 1;
    for (int back : {1, 2, 4}) {
      if (back > ply_) break;
      const Move earlier = search_.stack_[ply_ - back].move;
      if (earlier == kNullMove) continue;
      tables[found++] = &search_.continuation_[static_cast<int>(moved_piece(earlier))]
                                              [square_index(to_square(earlier))];
    }
    const auto& history = search_.history_[static_cast<int>(us)];
    for (std::size_t i = 0; i < list.size(); ++i) {
      const Move move = list[i];
      if (move == hash_move_) continue;
      const int to = square_index(to_square(move));
      const int piece = static_cast<int>(moved_piece(move));
      int score = history[search_.threatIndex(move, ply_)][square_index(from_square(move)) * 64 + to];
      for (const PieceTo* table : tables) score += (*table)[piece][to];
      moves_[end_++] = {move, score};
    }
    // Safe checks first. The lowest bit marks them, so that next() can take the bonus out
    // again: the pruning rules go by the history alone.
    if (const int bonus = search_.params_.check_bonus; bonus != 0) {
      CheckSquares checks;
      for (int i = current_; i < end_; ++i) {
        const Move move = moves_[i].move;
        const bool safe_check =
            promotion_piece(move) == PieceType::None && checks.direct(position_, move) &&
            search_.see(position_, from_square(move), to_square(move), true) >= -75;
        moves_[i].score = 2 * (moves_[i].score + (safe_check ? bonus : 0)) + safe_check;
      }
    }
  }

  Search& search_;
  const Position& position_;
  const int ply_;
  const Move hash_move_;
  const std::vector<Move>* const root_moves_;
  Stage stage_ = Stage::Hash;
  bool tactical_ready_ = false;
  bool see_known_ = false;
  int see_score_ = 0;
  int score_ = 0;
  int current_ = 0;
  int end_ = 0;
  int losing_ = 0;  // Losing captures so far, at the start of moves_.
  MoveList tactical_;
  ScoredMove moves_[MoveList::kCapacity];
};

void Search::findPawnSlot(const Position& position, int ply) {
  const std::uint64_t pawns =
      (position.pieces(Color::White, PieceType::Pawn) * 0x9e3779b97f4a7c15ULL) ^
      (position.pieces(Color::Black, PieceType::Pawn) * 0xc2b2ae3d27d4eb4fULL);
  stack_[ply].pawn_slot = static_cast<int>((pawns ^ (pawns >> 32)) % kPawnHistorySize);
}

void Search::findThreats(const Position& position, int ply) {
  stack_[ply].threats =
      params_.history_threats ? attackedBy(position, opposite(position.side_to_move())) : 0;
}

int Search::negamax(Position& position, int depth, int alpha, int beta, int ply,
                    bool allow_null, bool cut_node) {
  const bool root = ply == 0;
  const Color us = position.side_to_move();

  if (!root && isRepetition(position, ply)) {
    countNode();
    return drawScore(position);
  }
  // Mate on the hundredth ply still counts, so this has to look at the moves. It comes
  // before the quiescence search, which does not look at the clock.
  if (!root && position.halfmove_clock() >= 100) {
    countNode();
    if (position.inCheck(us)) {
      MoveList evasions;
      generateLegalMoves(position, evasions);
      if (evasions.empty()) return -kScoreMate + ply;
    }
    return drawScore(position);
  }
  if (depth <= 0 || ply >= kMaxDepth) {
    return quiescence(position, alpha, beta, ply);
  }
  if (shouldAbort()) {
    return 0;
  }
  if (root) {
    root_best_move_ = kNullMove;
  } else if (position.hasInsufficientMaterial() || is_corner_draw(position)) {
    return drawScore(position);
  }

  const bool in_check = position.inCheck(us);
  int new_depth = depth - 1;
  const bool pv_node = beta - alpha > 1;
  const Move excluded = stack_[ply].excluded;
  stack_[ply].in_check = in_check;
  const int prior_reduction = stack_[ply].reduction;
  stack_[ply].reduction = 0;
  if (ply + 1 < kMaxPly) stack_[ply + 1].cutoffs = 0;

  // A move that repeats an earlier position is available: at least a draw.
  if (!root && alpha < drawScore(position) && hasUpcomingRepetition(position, ply)) {
    alpha = drawScore(position);
    if (alpha >= beta) return alpha;
  }

  // Mate distance: nothing below here can beat a shorter mate that is already found, as the
  // worst is to be mated now and the best is to mate with the next move.
  if (!root) {
    alpha = std::max(alpha, -kScoreMate + ply);
    beta = std::min(beta, kScoreMate - ply - 1);
    if (alpha >= beta) return alpha;
  }

  const ZobristKey key = position.key();
  TTEntry tt_entry;
  const bool tt_hit = tt_->probe(key, tt_entry);
  const int tt_score = tt_hit ? score_from_tt(tt_entry.score, ply) : 0;
  Move hash_move = tt_hit ? tt_entry.bestMove : kNullMove;
  if (root && root_first_ != kNullMove) hash_move = root_first_;
  if (excluded == kNullMove) stack_[ply].tt_pv = pv_node || (tt_hit && tt_entry.pv);
  const bool tt_pv = stack_[ply].tt_pv;

  // Near the fifty-move limit a stored score may no longer be reachable.
  if (tt_hit && !root && !pv_node && excluded == kNullMove && tt_entry.depth >= depth &&
      position.halfmove_clock() + depth < 100) {
    if (tt_entry.bound == BoundType::Exact ||
        (tt_entry.bound == BoundType::Lower && tt_score >= beta) ||
        (tt_entry.bound == BoundType::Upper && tt_score <= alpha)) {
      return tt_score;
    }
  }

  // Internal iterative reduction: with no hash move, search a ply shallower.
  if (hash_move == kNullMove && excluded == kNullMove && depth >= 4) {
    --depth;
    --new_depth;
  }

  // The hash table keeps the raw evaluation; the correction is applied fresh.
  int raw_eval = kNoEval;
  if (!in_check && excluded == kNullMove) {
    raw_eval = tt_hit && tt_entry.eval != kNoEval ? tt_entry.eval : rawEvaluation(position);
  }
  int correction = 0;  // A big one marks a position that is hard to judge.
  const int static_eval = in_check                ? 0
                          : excluded != kNullMove ? stack_[ply].static_eval
                                                  : corrected(position, raw_eval, ply, &correction);
  stack_[ply].static_eval = static_eval;
  const bool improving = !in_check && ply >= 2 && static_eval > stack_[ply - 2].static_eval;

  // The opponent's last move did well if the evaluation went its way, which is known
  // before searching anything.
  if (params_.eval_diff_history != 0 && !in_check && excluded == kNullMove && ply >= 1 &&
      !stack_[ply - 1].in_check && stack_[ply - 1].move != kNullMove &&
      !is_tactical(stack_[ply - 1].move)) {
    const Move previous = stack_[ply - 1].move;
    // Both evaluations are from the side to move's view. The 19 makes up for moving
    // away from having the move.
    const int gain = std::clamp(-(static_eval + stack_[ply - 1].static_eval), -60, 55) + 19;
    nudge(history_[static_cast<int>(opposite(us))][threatIndex(previous, ply - 1)]
                  [square_index(from_square(previous)) * 64 + square_index(to_square(previous))],
          gain * params_.eval_diff_history, kHistoryLimit);
  }

  // The evaluation the pruning below uses: the hash score where its bound says it
  // is closer to the truth than the static evaluation.
  int eval = static_eval;
  if (params_.tt_eval && tt_hit && !in_check && excluded == kNullMove && !isMateScore(tt_score) &&
      (tt_entry.bound == BoundType::Exact ||
       (tt_entry.bound == BoundType::Lower && tt_score > static_eval) ||
       (tt_entry.bound == BoundType::Upper && tt_score < static_eval))) {
    eval = tt_score;
  }

  // Hindsight: the parent reduced this node a lot and the evaluation did not get
  // worse for the parent's opponent, so search it deeper; or both evaluations say
  // the position is calm, so a reduced search was enough.
  if (!in_check && excluded == kNullMove && ply >= 1 && !stack_[ply - 1].in_check &&
      stack_[ply - 1].move != kNullMove) {
    const int parent_eval = stack_[ply - 1].static_eval;
    if (params_.hindsight_extension && prior_reduction >= 3 && static_eval <= -parent_eval) {
      ++depth;
      ++new_depth;
    }
    if (prior_reduction >= 1 && depth >= 2 && static_eval + parent_eval > params_.hindsight_margin) {
      --depth;
      --new_depth;
    }
  }
  findPawnSlot(position, ply);

  // Shortcuts that give up on a position without looking at all its moves.
  const bool may_shortcut = !full_width_ && !in_check && !pv_node && excluded == kNullMove;

  // Reverse futility: so far above beta that a shallow search will not change it.
  if (may_shortcut && depth <= params_.rfp_max_depth && !isMateScore(beta) &&
      eval - params_.rfp_margin * (depth - (improving ? 1 : 0)) >= beta) {
    return beta + (eval - beta) * (1024 - params_.rfp_blend) / 1024;
  }

  // Razoring: far below alpha near the leaves, see whether captures can help.
  if (may_shortcut && depth <= 3) {
    if (eval + params_.razor_margin * depth < alpha) {
      const int score = quiescence(position, alpha, beta, ply);
      if (aborted_) {
        return 0;
      }
      if (depth == 1 || score < alpha) {
        return score;
      }
    }
  }

  // Null move pruning: if passing still beats beta, a real move should too. That
  // reasoning fails in zugzwang, which is mostly a problem with only pawns left.
  if (may_shortcut && allow_null && depth >= 3 && eval >= beta &&
      static_eval >= beta - params_.nmp_depth_margin * depth + params_.nmp_base &&
      !(params_.nmp_tt_guard && tt_hit && tt_entry.bound == BoundType::Upper && tt_score < beta) &&
      !isMateScore(beta) && position.hasNonPawnMaterial(us)) {
    // Shallower the more depth there is and the further ahead it already is.
    const int null_depth =
        std::max(0, depth - 4 - depth / 3 - std::min((eval - beta) / params_.null_lead_divisor, 3));

    Undo undo;
    key_history_.push_back(key);
    stack_[ply].move = kNullMove;
    stack_[ply + 1].double_extensions = stack_[ply].double_extensions;
    doNullMove(position, undo);
    const int score =
        -negamax(position, null_depth, -beta, -beta + 1, ply + 1, false, !cut_node);
    undoNullMove(position, undo);
    key_history_.pop_back();
    if (aborted_) {
      return 0;
    }
    if (score >= beta) {
      const int result = isMateScore(score) ? beta : score;  // A mate after passing proves nothing.
      if (depth < params_.nmp_verify_depth) return result;
      // Deep down, check with a real search (without passing) that it holds.
      const int verified = negamax(position, null_depth, beta - 1, beta, ply, false, false);
      if (aborted_) return 0;
      if (verified >= beta) return result;
    }
  }

  // Another position's move can turn up here if two share a hash key.
  const bool hash_move_legal =
      hash_move != kNullMove &&
      (root ? std::find(root_moves_.begin(), root_moves_.end(), hash_move) != root_moves_.end()
            : isLegalMove(position, hash_move));
  MovePicker picker(*this, position, ply, hash_move_legal ? hash_move : kNullMove,
                    root ? &root_moves_ : nullptr);

  // ProbCut: if a good capture beats beta by a margin at reduced depth, trust it.
  if (may_shortcut && depth >= 5 && !isMateScore(beta)) {
    constexpr int kProbcutReduction = 4;
    const int probcut_beta = beta + params_.probcut_margin;
    const MoveList& tactical = picker.tactical();
    for (std::size_t i = 0; i < tactical.size(); ++i) {
      const Move move = tactical[i];
      if (!is_capture(move) ||
          see(position, from_square(move), to_square(move)) < probcut_beta - static_eval) {
        continue;
      }
      Undo undo;
      stack_[ply].move = move;
      stack_[ply + 1].double_extensions = stack_[ply].double_extensions;
      makeMove(position, move, undo);
      // Cheap test first, then the real one.
      int score = -quiescence(position, -probcut_beta, -probcut_beta + 1, ply + 1);
      if (!aborted_ && score >= probcut_beta) {
        score = -negamax(position, depth - 1 - kProbcutReduction, -probcut_beta,
                         -probcut_beta + 1, ply + 1, true, !cut_node);
      }
      unmakeMove(position, move, undo);
      if (aborted_) {
        return 0;
      }
      if (score >= probcut_beta) {
        tt_->store(key, move, score_to_tt(score, ply), depth - kProbcutReduction,
                   BoundType::Lower, raw_eval);
        return score;
      }
    }
  }

  // Singular extension: search the hash move deeper if nothing else comes close.
  int singular_extension = 0;
  if (hash_move_legal && excluded == kNullMove && depth >= 6 && tt_hit &&
      tt_entry.depth >= depth - 3 && tt_entry.bound != BoundType::Upper &&
      !isMateScore(tt_score) && !root && ply < 2 * root_depth_) {
    const int singular_beta = tt_score - params_.singular_margin * depth / 16;
    stack_[ply].excluded = hash_move;
    const int score = negamax(position, (depth - 1) / 2, singular_beta - 1, singular_beta, ply,
                              false, cut_node);
    stack_[ply].excluded = kNullMove;
    if (aborted_) {
      return 0;
    }
    if (score < singular_beta) {
      singular_extension = 1;
      // Far below: extend more, a limited number of times on one line.
      if (!pv_node && stack_[ply].double_extensions < params_.se_max_double) {
        if (score < singular_beta - params_.se_double_margin) singular_extension = 2;
        if (!is_tactical(hash_move) && score < singular_beta - params_.se_triple_margin) {
          singular_extension = 3;
        }
      }
    } else if (!pv_node && !full_width_ && singular_beta >= beta) {
      return singular_beta;  // Even without the best move there is a cutoff.
    } else if (tt_score >= beta) {
      singular_extension = -params_.se_negative;  // Others would do too: the hash move needs less.
    } else if (cut_node) {
      singular_extension = -params_.se_cut_negative;
    }
  }

  const int original_alpha = alpha;
  int best_score = -kScoreInfinity;
  Move best_move = kNullMove;
  int move_number = 0;  // Not counting the hash move.
  CheckSquares checks;
  MoveList quiets_tried, captures_tried;

  // The quiet histories are updated by threat, so a quiet hash move needs them now;
  // otherwise they are found when the quiet moves come up.
  if (hash_move_legal && !is_tactical(hash_move)) findThreats(position, ply);

  for (Move move = picker.next(); move != kNullMove; move = picker.next()) {
    if (move == excluded) continue;
    const bool is_hash_move = move == hash_move;
    if (!is_hash_move) ++move_number;

    // Only quiet moves are skipped for coming late or for a hopeless evaluation, but
    // captures may be reduced too. Checks are tested last
    // because that is the expensive part.
    const bool may_reduce = !full_width_ && !in_check && !is_hash_move &&
                            promotion_piece(move) == PieceType::None;
    const bool have_safe_move = best_score > -kMateThreshold;

    bool prune = false;
    int most = -kScoreInfinity;  // What a move skipped for a hopeless evaluation may be worth.
    if (may_reduce && !is_capture(move) && (!pv_node || (params_.pv_prune && !root)) &&
        have_safe_move) {
      int move_limit = params_.lmp_base + params_.lmp_depth_sq_coeff * depth * depth;
      if (!improving) move_limit /= 2;
      const int history = picker.quietScore();
      move_limit += history * params_.lmp_history / 65536;
      const int futility_margin = params_.futility_margin_per_depth * std::max(1, new_depth) +
                                  history * params_.futility_history / 8192;
      const bool hopeless = new_depth <= 3 && static_eval + futility_margin < alpha;
      if (hopeless && !isMateScore(alpha)) most = static_eval + futility_margin;
      prune = move_number > move_limit || hopeless ||
              // History pruning: quiet moves that have kept failing.
              (depth <= params_.hist_prune_depth &&
               history < -params_.hist_prune_margin * depth);
    }
    bool condemned = false;  // Pruned even if it gives check.
    // SEE pruning: skip moves that lose material outright near the leaves.
    if (!prune && !root && !full_width_ && !in_check && !is_hash_move &&
        have_safe_move && depth <= 8 && promotion_piece(move) == PieceType::None) {
      // A good history allows a bigger loss, a bad one less, but never none at all.
      const int threshold = std::min(
          0, is_capture(move) ? -params_.see_capture_margin * depth -
                                    captureHistory(move) * params_.see_capture_history / 8192
                              : -params_.see_quiet_margin * depth * depth -
                                    picker.quietScore() * params_.see_history / 8192);
      const int see_score = picker.seeOf(move);
      prune = see_score < threshold;
      condemned = params_.see_checks && prune &&
                  (is_capture(move) || see_score < -params_.see_capture_margin * depth);
    }
    // Checks are not pruned, unless condemned.
    bool gives_check = false;
    if (prune) {
      gives_check = !condemned && checks.givenBy(position, move);
      if (!gives_check) {
        best_score = std::max(best_score, most);
        continue;
      }
    }
    int reduction = 0;
    int fine_reduction = 0;  // In 1024ths of a ply.
    if (may_reduce && depth >= params_.lmr_min_depth &&
        move_number > params_.lmr_move_threshold) {
      fine_reduction = lmr_table_[std::min(depth, kLmrMaxDepth - 1)]
                                 [std::min(move_number, kLmrMaxMoves - 1)];
      if (pv_node) fine_reduction -= 1024;
      if (tt_pv) fine_reduction -= params_.lmr_ttpv;
      if (!improving) fine_reduction += params_.lmr_not_improving;
      if (cut_node) fine_reduction += params_.lmr_cut_node;
      if (hash_move_legal && is_capture(hash_move) && !is_capture(move)) {
        fine_reduction += params_.lmr_tt_capture;
      }
      if (ply + 1 < kMaxPly && stack_[ply + 1].cutoffs > 2) fine_reduction += params_.lmr_cutoffs;
      fine_reduction -= std::min(std::abs(correction), 100) * params_.lmr_correction;
      if (is_capture(move)) {
        fine_reduction -= 1024 + captureHistory(move) / 8;
      } else {
        fine_reduction -= quietHistory(us, move, ply) * 1024 / params_.lmr_history_divisor;
      }
      reduction = std::clamp(fine_reduction / 1024, 0, std::max(0, new_depth - 1));
    }
    if (gives_check || (reduction > 0 && checks.givenBy(position, move))) {
      reduction = std::clamp((fine_reduction - 1024) / 1024, 0, std::max(0, new_depth - 1));
    }

    const int extension = is_hash_move ? singular_extension : 0;
    const int move_depth = new_depth + extension;
    Undo undo;
    stack_[ply].move = move;
    stack_[ply + 1].double_extensions = stack_[ply].double_extensions + (extension >= 2);
    stack_[ply + 1].reduction = 0;
    const std::uint64_t nodes_before = nodes_searched_.load(std::memory_order_relaxed);
    makeMove(position, move, undo);
    int score;
    if (best_score == -kScoreInfinity) {
      score = -negamax(position, move_depth, -beta, -alpha, ply + 1, true,
                       !pv_node && !cut_node);
    } else {
      // A reduced search is expected to fail, which makes the child a cut node.
      stack_[ply + 1].reduction = reduction;
      score = -negamax(position, move_depth - reduction, -alpha - 1, -alpha, ply + 1, true,
                       reduction > 0 || !cut_node);
      stack_[ply + 1].reduction = 0;
      if (reduction > 0 && score > alpha) {
        int full_depth = move_depth;
        if (!root) {
          // Trust a clear success with more depth and a narrow one with less.
          full_depth += (score > best_score + 60) - (score < best_score + 10);
        }
        if (full_depth > move_depth - reduction) {
          score = -negamax(position, full_depth, -alpha - 1, -alpha, ply + 1, true,
                           !cut_node);
        }
        // It did better than its place in the order suggested.
        if (!aborted_ && !is_tactical(move)) {
          const int bonus = std::min(params_.history_bonus * depth, params_.history_bonus_max);
          updateContinuation(move, bonus * params_.lmr_research_bonus / 1024, ply);
        }
      }
      if (score > alpha && score < beta) {
        score = -negamax(position, move_depth, -beta, -alpha, ply + 1, true, false);
      }
    }
    unmakeMove(position, move, undo);

    // Everything below records the score, so stop here if it is not a real one.
    if (aborted_) {
      return 0;
    }

    if (root) {
      root_effort_[square_index(from_square(move)) * 64 + square_index(to_square(move))] +=
          nodes_searched_.load(std::memory_order_relaxed) - nodes_before;
    }
    if (score > best_score) {
      best_score = score;
      best_move = move;
      if (root) root_best_move_ = move;
    }
    if (score > alpha) {
      alpha = score;
      if (root) root_raised_ = move;
      if (score >= beta) {
        ++stack_[ply].cutoffs;
        // The evaluation was no sign of this, so there is more to learn.
        const bool surprise = params_.surprise_bonus && !in_check && static_eval <= score;
        const int history_depth = depth + surprise;
        updateCutoffTables(us, move, history_depth, ply);
        if (!is_tactical(move)) {
          const int malus =
              std::min(params_.history_bonus * history_depth, params_.history_bonus_max);
          for (std::size_t n = 0; n < quiets_tried.size(); ++n) {
            updateQuietHistories(us, quiets_tried[n], -malus, ply);
          }
        }
        for (std::size_t n = 0; n < captures_tried.size(); ++n) {
          updateCaptureHistory(captures_tried[n], history_depth, false);
        }
        break;
      }
    }
    if (!is_tactical(move)) quiets_tried.push(move);
    else if (is_capture(move)) captures_tried.push(move);
  }

  if (best_score == -kScoreInfinity) {
    if (excluded != kNullMove) return alpha;  // The excluded move was the only one.
    return in_check ? -kScoreMate + ply : drawScore(position);
  }

  const BoundType bound = best_score >= beta            ? BoundType::Lower
                          : best_score > original_alpha ? BoundType::Exact
                                                        : BoundType::Upper;
  if (excluded != kNullMove) {
    return best_score;  // Not the whole position, so not for the tables below.
  }
  if (!in_check && !isMateScore(best_score) &&
      (!is_tactical(best_move) || (params_.corr_fail_low && bound == BoundType::Upper)) &&
      !(bound == BoundType::Lower && best_score <= static_eval) &&
      !(bound == BoundType::Upper && best_score >= static_eval)) {
    updateCorrection(position, best_score - static_eval, depth, ply);
  }
  tt_->store(key, best_move, score_to_tt(best_score, ply), depth, bound, raw_eval, tt_pv);
  return best_score;
}

Move Search::start(Position& position, int maxDepth, std::uint64_t maxNodes, int maxTimeMs) {
  SearchLimits limits;
  limits.max_depth = maxDepth;
  limits.max_nodes = maxNodes;
  limits.hard_time_ms = maxTimeMs;
  limits.soft_time_ms = maxTimeMs;
  return start(position, limits);
}

Move Search::start(Position& position, const SearchLimits& limits) {
  if (!clock_started_) clock_start_ = Clock::now().time_since_epoch().count();
  clock_started_ = false;
  tt_->newSearch();
  if (limits.mate_in > 0) {
    tt_->clear();  // Results of earlier, selective searches could hide the mate.
  }

  // The helpers run the same search and share what they find through the hash
  // table. Only this thread watches the limits and decides on the move.
  SearchLimits helper_limits;
  helper_limits.mate_in = limits.mate_in;
  helper_limits.analysis = limits.analysis;
  helper_limits.search_moves = limits.search_moves;
  helper_limits.game_history = limits.game_history;
  std::vector<std::thread> threads;
  for (std::size_t i = 0; i < helpers_.size(); ++i) {
    Search* helper = helpers_[i].get();
    helper->prepare(false);
    helper->nodes_searched_ = 0;
    // Starting every other helper a ply deeper keeps them from moving in step.
    threads.emplace_back([helper, position, helper_limits, i]() mutable {
      helper->iterate(position, helper_limits, 1 + static_cast<int>(i + 1) % 2);
    });
  }
  const Move best_move = iterate(position, limits, 1);
  for (auto& helper : helpers_) helper->stop();
  for (std::thread& thread : threads) thread.join();
  return best_move;
}

Move Search::iterate(Position& position, const SearchLimits& limits, int first_depth) {
  const Clock::time_point start_time = Clock::now();
  const bool has_previous_score = last_score_valid_ && !isMateScore(last_completed_score_);
  const int previous_score = last_completed_score_;
  startNewSearch();
  if (eval_cache_network_ != nnue::networkId()) {
    eval_cache_.clear();
    eval_cache_network_ = nnue::networkId();
  }
  last_score_key_ = position.key();
  last_score_valid_ = false;
  last_root_move_ = kNullMove;
  // This thread's share of the limit.
  max_nodes_ = limits.max_nodes == 0 ? 0 : std::max<std::uint64_t>(1, limits.max_nodes / (helpers_.size() + 1));
  hard_time_ms_ = limits.hard_time_ms;
  full_width_ = limits.mate_in > 0;

  const int contempt = limits.analysis || full_width_ ? 0 : contempt_;
  draw_score_[static_cast<int>(position.side_to_move())] = -contempt;
  draw_score_[static_cast<int>(opposite(position.side_to_move()))] = contempt;

  MoveList legal_moves;
  generateLegalMoves(position, legal_moves);
  root_moves_.clear();
  for (std::size_t i = 0; i < legal_moves.size(); ++i) {
    const Move move = legal_moves[i];
    if (limits.search_moves.empty() ||
        std::find(limits.search_moves.begin(), limits.search_moves.end(), move) !=
            limits.search_moves.end()) {
      root_moves_.push_back(move);
    }
  }
  if (root_moves_.empty()) {
    last_completed_score_ =
        position.inCheck(position.side_to_move()) ? -kScoreMate : kScoreDraw;
    last_score_valid_ = true;
    return kNullMove;
  }

  key_history_.clear();
  if (limits.game_history) {
    key_history_ = *limits.game_history;
    if (!key_history_.empty() && key_history_.back() == position.key()) {
      key_history_.pop_back();
    }
  }
  key_history_.reserve(key_history_.size() + kMaxPly);

  // Something legal to play even if the first iteration does not finish.
  Move best_move = root_moves_[0];
  int prev_score = 0;
  MoveDifficulty difficulty(has_previous_score, previous_score);

  for (int depth = first_depth; depth <= std::min(limits.max_depth, kMaxDepth); ++depth) {
    root_depth_ = depth;
    root_raised_ = kNullMove;
    root_first_ = last_root_move_;
    const int lean = depth == first_depth
                         ? 0
                         : params_.optimism * prev_score / (std::abs(prev_score) + 70);
    optimism_[static_cast<int>(position.side_to_move())] = lean + contempt;
    optimism_[static_cast<int>(opposite(position.side_to_move()))] = -lean - contempt;
    const auto search_root = [&](int alpha, int beta) {
      return negamax(position, depth, alpha, beta, 0, false, false);
    };

    int score;
    if (depth >= 3 && !isMateScore(prev_score)) {
      int delta = params_.aspiration_window;
      int alpha = prev_score - delta;
      int beta = prev_score + delta;
      while (true) {
        score = search_root(alpha, beta);
        if (aborted_ || (score > alpha && score < beta)) break;
        if (score <= alpha) {
          if (params_.asp_low_beta) beta = (alpha + beta) / 2;
          alpha = std::max(alpha - delta, -kScoreInfinity);
          root_raised_ = kNullMove;
        } else {
          beta = std::min(beta + delta, kScoreInfinity);
          root_first_ = root_best_move_;
        }
        delta *= 2;
        if (delta > 1000) {
          score = search_root(-kScoreInfinity, kScoreInfinity);
          break;
        }
      }
    } else {
      score = search_root(-kScoreInfinity, kScoreInfinity);
    }
    if (aborted_) {
      // The old best move is searched first, so one that beat it since is better.
      if (root_raised_ != kNullMove) best_move = last_root_move_ = root_raised_;
      break;
    }

    const bool same_best_move = root_best_move_ == best_move;
    best_move = root_best_move_;
    prev_score = score;
    last_completed_score_ = score;
    last_score_valid_ = true;
    last_root_move_ = best_move;

    if (limits.on_depth) {
      SearchInfo info;
      info.depth = depth;
      info.score = score;
      info.nodes = nodesSearched();
      info.elapsed_ms = static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_time)
              .count());
      info.hashfull = tt_->hashfull();
      info.best_move = best_move;
      info.pv = getPV(position);
      limits.on_depth(info);
    }

    if (limits.mate_in > 0) {
      if (score >= kMateThreshold && mateInMoves(score) <= limits.mate_in) break;
    } else if (isMateScore(score) && kScoreMate - std::abs(score) <= depth) {
      break;  // Searched past the mate already, so going deeper cannot improve it.
    }

    // Do not start an iteration that is unlikely to finish in the time left.
    const double scale = difficulty.update(
        same_best_move, score,
        static_cast<double>(root_effort_[square_index(from_square(best_move)) * 64 +
                                         square_index(to_square(best_move))]) /
            std::max<std::uint64_t>(1, nodes_searched_.load(std::memory_order_relaxed)));
    if (limits.soft_time_ms > 0 && !pondering_ && depth >= 4 &&
        (elapsedMs() >= limits.soft_time_ms * scale ||
         (root_moves_.size() == 1 && depth >= 8))) {
      break;
    }
  }

  return best_move;
}

int Search::getScore(const Position& position) const {
  if (position.key() == last_score_key_) {
    return last_score_valid_ ? last_completed_score_ : 0;
  }
  TTEntry tt_entry;
  return tt_->probe(position.key(), tt_entry) ? score_from_tt(tt_entry.score, 0) : 0;
}

std::vector<Move> Search::getPV(const Position& position) const {
  std::vector<Move> pv;
  std::vector<ZobristKey> seen;
  Position current = position;

  // Follow the best moves in the hash table, checking each one is legal.
  while (static_cast<int>(pv.size()) < kMaxDepth) {
    Move move = kNullMove;
    TTEntry tt_entry;
    if (pv.empty() && last_score_valid_ && position.key() == last_score_key_) {
      move = last_root_move_;
    } else if (tt_->probe(current.key(), tt_entry)) {
      move = tt_entry.bestMove;
    }

    if (move == kNullMove || !isLegalMove(current, move)) {
      break;
    }

    pv.push_back(move);
    seen.push_back(current.key());
    current.apply_move(move);
    if (std::find(seen.begin(), seen.end(), current.key()) != seen.end()) {
      break;  // The line repeats; following it further would only loop.
    }
  }
  return pv;
}

}  // namespace aurora
