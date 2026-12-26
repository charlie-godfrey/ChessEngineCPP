#pragma once

#include <array>
#include <string>
#include <vector>

namespace aurora {

// Margins are in centipawns. searchParamList() names them all for the JSON files
// and the tuning tools.
struct SearchParams {
  int aspiration_window = 16;

  int rfp_max_depth = 8;  // Reverse futility pruning.
  int rfp_margin = 90;    // Per depth.
  int razor_margin = 467;  // Per depth.
  int futility_margin_per_depth = 53;
  int probcut_margin = 206;
  int null_lead_divisor = 175;  // The null move search is a ply shallower per this much lead.

  int lmp_base = 11;
  int lmp_depth_sq_coeff = 1;

  int lmr_min_depth = 3;
  int lmr_move_threshold = 1;
  int lmr_base = 61;      // Hundredths of a ply.
  int lmr_divisor = 180;  // Hundredths. Larger reduces late moves less.
  int lmr_history_divisor = 10464;  // History worth one ply of reduction.
  int lmr_not_improving = 869;     // Extra reduction, in 1024ths of a ply.
  int lmr_cut_node = 741;          // The same where a cutoff is expected.

  int singular_margin = 33;  // Per depth, in sixteenths of a centipawn.

  int history_bonus = 157;  // Per depth.
  int history_bonus_max = 1085;
  int correction_weight = 66;
  int see_quiet_margin = 10;     // Quiet moves losing more than this * depth^2 are skipped.
  int see_capture_margin = 91;  // Captures losing more than this * depth are skipped.

  // Added 22 December 2026, untuned. Each can be tuned to "off": the comment says how.
  // Singular extensions: +2 when the rest fall this far below the singular beta, +3
  // further still (quiet hash moves only); at most se_max_double of them on a line.
  int se_double_margin = 15;   // Off at the maximum.
  int se_triple_margin = 115;  // Off at the maximum.
  int se_max_double = 8;       // 0 = off.
  int se_negative = 2;         // Plies taken off the hash move when even it is not needed (0 = off).
  int se_cut_negative = 1;     // The same at an expected cut node (0 = off).
  // Late move reductions, in 1024ths of a ply (0 = off).
  int lmr_ttpv = 737;        // Less on lines that were a PV.
  int lmr_tt_capture = 141;   // More for quiet moves when the hash move is a capture.
  int lmr_cutoffs = 660;     // More when the other moves here keep being refuted.
  // Hindsight: a ply more after a big reduction that was not needed, a ply less
  // when both sides' evaluations say the position is quiet.
  int hindsight_extension = 1;      // 0 = off.
  int hindsight_margin = 121;       // Off at the maximum.
  int tt_eval = 1;                  // Use the hash score as the evaluation where its bound allows (0 = off).
  int rfp_blend = 496;              // Reverse futility returns this share (/1024) of the way back to beta (0 = off).
  int nmp_verify_depth = 14;        // Verify null move cutoffs from this depth (off at the maximum).
  int nmp_tt_guard = 1;             // No null move when the hash says the score is below beta (0 = off).
  int nmp_depth_margin = 2;         // Null move allowed from beta - this * depth + nmp_base (0, 0 = as before).
  int nmp_base = 32;
  int hist_prune_depth = 4;         // Prune quiet moves with bad history up to this depth (0 = off).
  int hist_prune_margin = 1335;     // Per depth.
  int history_threats = 1;          // Split quiet history by whether from and to are attacked (0 = off).
  // More correction histories (0 = off): minor pieces, major pieces, and by the
  // move that led here.
  int correction_minor = 50;
  int correction_major = 32;
  int correction_continuation = 32;
  int q_standpat_blend = 655;       // Stand pat above beta returns this share (/1024) back to beta (0 = off).
  int q_see_margin = 28;             // Quiescence skips captures losing more than this.
  int fifty_scale = 359;            // Evaluation times (fifty_scale - halfmove clock) / fifty_scale (off at the maximum).

  // A second group, not yet tuned here: the starting values are the tuned ones of
  // Stockfish, Reckless and PlentyChess (22 December 2026), converted to Aurora's
  // centipawns and history sizes.
  // Quiescence: captures searched before only promotions, recaptures and checks are
  // left (8 = off).
  int q_move_limit = 2;
  int q_evasion_history = 1;    // Order the quiet replies to a check by history (0 = off).
  int q_futility_margin = 85;  // Skip captures that end up this far short of alpha (off at the maximum).
  // Late move reductions: less where the evaluation has been wrong, in 1024ths of a
  // ply per centipawn of correction, and the share (/1024) of the usual history bonus
  // given when a reduced move does better than expected (0 = off).
  int lmr_correction = 9;
  int lmr_research_bonus = 844;
  // History in the other pruning rules, each per 8192 of history: centipawns, moves
  // in eighths, and centipawns for quiet moves and for captures (0 = off).
  int futility_history = 136;
  int lmp_history = 67;
  int see_history = 222;
  int see_capture_history = 190;
  // Evaluation: up with a lot of material and down with little, by this share (/1024)
  // at the extremes; and a lean, in centipawns at most, towards the side that the
  // last iteration found to be ahead (0 = off).
  int material_scale = 110;
  int optimism = 4;

  int eval_diff_history = 15;  // History per centipawn a quiet move changed the evaluation by (0 = off).

  // Move ordering: history added for a quiet check that loses at most 75 centipawns (0 = off).
  int check_bonus = 8192;
  // Continuation histories shrink by this share (/1024) of the sum over the earlier moves,
  // instead of each by its own size (0 = off).
  int cont_base = 1024;
  int see_checks = 1;  // Checks that lose too much material are pruned like other moves.
  // Hash table: a result replaces one of the same position up to about this many plies
  // deeper, and any that is from an earlier search or not exact when this one is (0 = off).
  int tt_replace = 4;
  int surprise_bonus = 1;  // Bigger history changes when the evaluation did not see the cutoff coming.
  int pv_prune = 1;        // Skip late quiet moves at PV nodes too, except at the root.
  int corr_fail_low = 1;   // Learn from a node that failed low even if its best move is a capture.

  int delta_margin = 476;
  int quiescence_max_depth = 14;
  int q_check_extension = 1;
  int q_extension_margin = 2;
  int q_promo_extension = 1;
};

struct SearchParamInfo {
  const char* name;
  int SearchParams::*value;
  int min;
  int max;
  int step;  // A change big enough to matter; 0 if not worth tuning.
};

const std::vector<SearchParamInfo>& searchParamList();

struct EvalParams {
  int tempo_bonus = 28;

  // Material values (MG / EG)
  std::array<int, 5> piece_value_mg = {82, 337, 365, 477, 1025};
  std::array<int, 5> piece_value_eg = {94, 281, 297, 512, 936};

  // Pawn structure
  int doubled_pawn_penalty = -11;
  int isolated_pawn_penalty = -5;
  int backward_pawn_penalty = -9;
  std::array<int, 8> connected_bonus = {0, 7, 8, 12, 29, 48, 86, 0};

  // Passed pawn bonuses per rank (MG and EG)
  std::array<int, 8> passed_pawn_bonus_mg = {0, 5, 10, 17, 32, 70, 128, 0};
  std::array<int, 8> passed_pawn_bonus_eg = {0, 7, 13, 25, 45, 95, 175, 0};
  int passed_pawn_free_advance = 18;
  int passed_pawn_file_penalty = -7;
  int passed_pawn_king_proximity = 5;
  int rook_behind_passer_mg = 15;
  int rook_behind_passer_eg = 25;

  // Piece coordination
  int rook_open_file = 47;
  int rook_semi_open_file = 25;
  int knight_outpost_bonus = 54;
  int bishop_outpost_bonus = 35;

  // King safety
  int pawn_shield_bonus = 8;
  int king_castle_bonus = 5;
  int king_attack_count_weight = 69;
  int king_weak_sq_weight = 185;
  int king_open_file_weight = 42;
  int king_no_queen_divisor = 2;
  std::array<int, 6> king_attacker_weight = {0, 0, 81, 52, 44, 10};
  std::array<int, 6> safe_check_bonus = {0, 790, 635, 1080, 780, 0};

  // Threats
  std::array<int, 6> threat_by_minor = {0, 0, 30, 55, 80, 0};
  std::array<int, 6> threat_by_rook = {0, 0, 35, 0, 55, 0};
  int hanging_penalty = 69;
  int safe_pawn_threat = 173;
  int restricted_piece = 7;

  // Piece-specific bonuses
  int minor_behind_pawn = 16;
  int bishop_pawns_penalty = -3;
  int long_diagonal_bishop = 45;
  int trapped_rook = -47;
  int rook_on_queen_file = 7;
  int king_protector = -8;

  // Space
  int center_control_weight = 5;
  int enemy_territory_weight = 5;

  // Endgame
  int opposition_bonus = 15;
  int endgame_mat_threshold = 200;

  // Initiative
  int initiative_pawn_weight = 9;
  int initiative_both_flanks = 11;
  int initiative_offset = -110;
};

struct EngineParams {
  SearchParams search;
  EvalParams eval;
};

std::string engineParamsToJson(const EngineParams& params);
bool parseEngineParamsJson(const std::string& json, EngineParams& out);

}  // namespace aurora
