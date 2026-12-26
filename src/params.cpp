#include "params.h"

#include <cctype>
#include <charconv>
#include <sstream>

namespace aurora {
namespace {

bool find_key(const std::string& json, const std::string& key, std::size_t& pos) {
  const std::string token = "\"" + key + "\"";
  pos = json.find(token);
  return pos != std::string::npos;
}

bool parse_int_at(const std::string& json, std::size_t start, int& value) {
  while (start < json.size() && std::isspace(static_cast<unsigned char>(json[start]))) {
    ++start;
  }
  if (start >= json.size() || (json[start] != '-' && !std::isdigit(static_cast<unsigned char>(json[start])))) {
    return false;
  }
  const char* begin = json.data() + start;
  const char* end = json.data() + json.size();
  int out = 0;
  auto res = std::from_chars(begin, end, out);
  if (res.ec != std::errc()) {
    return false;
  }
  value = out;
  return true;
}

bool extract_int(const std::string& json, const std::string& key, int& out) {
  std::size_t pos = 0;
  if (!find_key(json, key, pos)) {
    return false;
  }
  pos = json.find(':', pos);
  if (pos == std::string::npos) {
    return false;
  }
  return parse_int_at(json, pos + 1, out);
}

template <std::size_t N>
bool extract_int_array(const std::string& json, const std::string& key, std::array<int, N>& out) {
  std::size_t pos = 0;
  if (!find_key(json, key, pos)) {
    return false;
  }
  pos = json.find('[', pos);
  if (pos == std::string::npos) {
    return false;
  }
  std::size_t idx = 0;
  std::size_t i = pos + 1;
  while (i < json.size() && idx < out.size()) {
    while (i < json.size() && (std::isspace(static_cast<unsigned char>(json[i])) || json[i] == ',')) {
      ++i;
    }
    if (i >= json.size() || json[i] == ']') {
      break;
    }
    int value = 0;
    if (!parse_int_at(json, i, value)) {
      return false;
    }
    out[idx++] = value;
    while (i < json.size() && json[i] != ',' && json[i] != ']') {
      ++i;
    }
  }
  return idx == out.size();
}

template <std::size_t N>
void write_int_array(std::ostringstream& out, const std::string& key, const std::array<int, N>& arr) {
  out << "\"" << key << "\":[";
  for (std::size_t i = 0; i < N; ++i) {
    if (i > 0) out << ",";
    out << arr[i];
  }
  out << "]";
}

}  // namespace

const std::vector<SearchParamInfo>& searchParamList() {
  using P = SearchParams;
  static const std::vector<SearchParamInfo> list = {
    {"aspiration_window", &P::aspiration_window, 5, 100, 5},
    {"rfp_max_depth", &P::rfp_max_depth, 0, 16, 0},
    {"rfp_margin", &P::rfp_margin, 20, 320, 12},
    {"razor_margin", &P::razor_margin, 100, 900, 40},
    {"futility_margin_per_depth", &P::futility_margin_per_depth, 40, 400, 25},
    {"probcut_margin", &P::probcut_margin, 60, 600, 30},
    {"null_lead_divisor", &P::null_lead_divisor, 60, 600, 30},
    {"lmp_base", &P::lmp_base, 0, 24, 1},
    {"lmp_depth_sq_coeff", &P::lmp_depth_sq_coeff, 0, 3, 0},
    {"lmr_min_depth", &P::lmr_min_depth, 2, 5, 0},
    {"lmr_move_threshold", &P::lmr_move_threshold, 1, 5, 0},
    {"lmr_base", &P::lmr_base, -100, 200, 15},
    {"lmr_divisor", &P::lmr_divisor, 120, 400, 15},
    {"lmr_history_divisor", &P::lmr_history_divisor, 1500, 40000, 1300},
    {"lmr_not_improving", &P::lmr_not_improving, 0, 3072, 150},
    {"lmr_cut_node", &P::lmr_cut_node, 0, 4096, 150},
    {"singular_margin", &P::singular_margin, 4, 120, 6},
    {"history_bonus", &P::history_bonus, 20, 400, 20},
    {"history_bonus_max", &P::history_bonus_max, 200, 4000, 200},
    {"correction_weight", &P::correction_weight, 0, 120, 6},
    {"see_quiet_margin", &P::see_quiet_margin, 0, 100, 5},
    {"see_capture_margin", &P::see_capture_margin, 0, 400, 15},
    {"se_double_margin", &P::se_double_margin, 0, 500, 8},
    {"se_triple_margin", &P::se_triple_margin, 0, 1000, 20},
    {"se_max_double", &P::se_max_double, 0, 16, 1},
    {"se_negative", &P::se_negative, 0, 3, 1},
    {"se_cut_negative", &P::se_cut_negative, 0, 2, 1},
    {"lmr_ttpv", &P::lmr_ttpv, 0, 3072, 150},
    {"lmr_tt_capture", &P::lmr_tt_capture, 0, 2048, 150},
    {"lmr_cutoffs", &P::lmr_cutoffs, 0, 3072, 150},
    {"hindsight_extension", &P::hindsight_extension, 0, 1, 1},
    {"hindsight_margin", &P::hindsight_margin, 50, 2000, 25},
    {"tt_eval", &P::tt_eval, 0, 1, 1},
    {"rfp_blend", &P::rfp_blend, 0, 1024, 64},
    {"nmp_verify_depth", &P::nmp_verify_depth, 6, 64, 2},
    {"nmp_tt_guard", &P::nmp_tt_guard, 0, 1, 1},
    {"nmp_depth_margin", &P::nmp_depth_margin, 0, 40, 3},
    {"nmp_base", &P::nmp_base, 0, 600, 30},
    {"hist_prune_depth", &P::hist_prune_depth, 0, 8, 1},
    {"hist_prune_margin", &P::hist_prune_margin, 200, 12000, 100},
    {"history_threats", &P::history_threats, 0, 1, 1},
    {"correction_minor", &P::correction_minor, 0, 160, 8},
    {"correction_major", &P::correction_major, 0, 160, 8},
    {"correction_continuation", &P::correction_continuation, 0, 160, 8},
    {"q_standpat_blend", &P::q_standpat_blend, 0, 1024, 64},
    {"q_see_margin", &P::q_see_margin, 0, 300, 15},
    {"fifty_scale", &P::fifty_scale, 100, 2000, 50},
    {"q_move_limit", &P::q_move_limit, 1, 8, 1},
    {"q_evasion_history", &P::q_evasion_history, 0, 1, 1},
    {"q_futility_margin", &P::q_futility_margin, 50, 2000, 25},
    {"lmr_correction", &P::lmr_correction, 0, 32, 2},
    {"lmr_research_bonus", &P::lmr_research_bonus, 0, 2048, 128},
    {"futility_history", &P::futility_history, 0, 400, 15},
    {"lmp_history", &P::lmp_history, 0, 400, 16},
    {"see_history", &P::see_history, 0, 600, 25},
    {"see_capture_history", &P::see_capture_history, 0, 600, 25},
    {"material_scale", &P::material_scale, 0, 400, 16},
    {"eval_diff_history", &P::eval_diff_history, 0, 96, 5},
    {"optimism", &P::optimism, 0, 150, 8},
    {"check_bonus", &P::check_bonus, 0, 16384, 1024},
    {"cont_base", &P::cont_base, 0, 1024, 128},
    {"see_checks", &P::see_checks, 0, 1, 1},
    {"tt_replace", &P::tt_replace, 0, 12, 1},
    {"surprise_bonus", &P::surprise_bonus, 0, 1, 1},
    {"pv_prune", &P::pv_prune, 0, 1, 1},
    {"corr_fail_low", &P::corr_fail_low, 0, 1, 1},
    {"delta_margin", &P::delta_margin, 20, 900, 25},
    {"quiescence_max_depth", &P::quiescence_max_depth, 4, 32, 0},
    {"q_check_extension", &P::q_check_extension, 0, 1, 0},
    {"q_extension_margin", &P::q_extension_margin, 0, 8, 0},
    {"q_promo_extension", &P::q_promo_extension, 0, 1, 0},
  };
  return list;
}

std::string engineParamsToJson(const EngineParams& params) {
  std::ostringstream out;
  out << "{";
  out << "\"search\":{";
  const char* separator = "";
  for (const SearchParamInfo& info : searchParamList()) {
    out << separator << "\"" << info.name << "\":" << params.search.*info.value;
    separator = ",";
  }
  out << "},\"eval\":{";
  out << "\"tempo_bonus\":" << params.eval.tempo_bonus << ",";
  write_int_array(out, "piece_value_mg", params.eval.piece_value_mg); out << ",";
  write_int_array(out, "piece_value_eg", params.eval.piece_value_eg); out << ",";
  out << "\"doubled_pawn_penalty\":" << params.eval.doubled_pawn_penalty << ",";
  out << "\"isolated_pawn_penalty\":" << params.eval.isolated_pawn_penalty << ",";
  out << "\"backward_pawn_penalty\":" << params.eval.backward_pawn_penalty << ",";
  write_int_array(out, "connected_bonus", params.eval.connected_bonus); out << ",";
  write_int_array(out, "passed_pawn_bonus_mg", params.eval.passed_pawn_bonus_mg); out << ",";
  write_int_array(out, "passed_pawn_bonus_eg", params.eval.passed_pawn_bonus_eg); out << ",";
  out << "\"passed_pawn_free_advance\":" << params.eval.passed_pawn_free_advance << ",";
  out << "\"passed_pawn_file_penalty\":" << params.eval.passed_pawn_file_penalty << ",";
  out << "\"passed_pawn_king_proximity\":" << params.eval.passed_pawn_king_proximity << ",";
  out << "\"rook_behind_passer_mg\":" << params.eval.rook_behind_passer_mg << ",";
  out << "\"rook_behind_passer_eg\":" << params.eval.rook_behind_passer_eg << ",";
  out << "\"rook_open_file\":" << params.eval.rook_open_file << ",";
  out << "\"rook_semi_open_file\":" << params.eval.rook_semi_open_file << ",";
  out << "\"knight_outpost_bonus\":" << params.eval.knight_outpost_bonus << ",";
  out << "\"bishop_outpost_bonus\":" << params.eval.bishop_outpost_bonus << ",";
  out << "\"pawn_shield_bonus\":" << params.eval.pawn_shield_bonus << ",";
  out << "\"king_castle_bonus\":" << params.eval.king_castle_bonus << ",";
  out << "\"king_attack_count_weight\":" << params.eval.king_attack_count_weight << ",";
  out << "\"king_weak_sq_weight\":" << params.eval.king_weak_sq_weight << ",";
  out << "\"king_open_file_weight\":" << params.eval.king_open_file_weight << ",";
  out << "\"king_no_queen_divisor\":" << params.eval.king_no_queen_divisor << ",";
  write_int_array(out, "king_attacker_weight", params.eval.king_attacker_weight); out << ",";
  write_int_array(out, "safe_check_bonus", params.eval.safe_check_bonus); out << ",";
  write_int_array(out, "threat_by_minor", params.eval.threat_by_minor); out << ",";
  write_int_array(out, "threat_by_rook", params.eval.threat_by_rook); out << ",";
  out << "\"hanging_penalty\":" << params.eval.hanging_penalty << ",";
  out << "\"safe_pawn_threat\":" << params.eval.safe_pawn_threat << ",";
  out << "\"restricted_piece\":" << params.eval.restricted_piece << ",";
  out << "\"minor_behind_pawn\":" << params.eval.minor_behind_pawn << ",";
  out << "\"bishop_pawns_penalty\":" << params.eval.bishop_pawns_penalty << ",";
  out << "\"long_diagonal_bishop\":" << params.eval.long_diagonal_bishop << ",";
  out << "\"trapped_rook\":" << params.eval.trapped_rook << ",";
  out << "\"rook_on_queen_file\":" << params.eval.rook_on_queen_file << ",";
  out << "\"king_protector\":" << params.eval.king_protector << ",";
  out << "\"center_control_weight\":" << params.eval.center_control_weight << ",";
  out << "\"enemy_territory_weight\":" << params.eval.enemy_territory_weight << ",";
  out << "\"opposition_bonus\":" << params.eval.opposition_bonus << ",";
  out << "\"endgame_mat_threshold\":" << params.eval.endgame_mat_threshold << ",";
  out << "\"initiative_pawn_weight\":" << params.eval.initiative_pawn_weight << ",";
  out << "\"initiative_both_flanks\":" << params.eval.initiative_both_flanks << ",";
  out << "\"initiative_offset\":" << params.eval.initiative_offset;
  out << "}}";
  return out.str();
}

bool parseEngineParamsJson(const std::string& json, EngineParams& out) {
  bool any = false;
  for (const SearchParamInfo& info : searchParamList()) {
    any |= extract_int(json, info.name, out.search.*info.value);
  }
  auto& ep = out.eval;


  any |= extract_int(json, "tempo_bonus", ep.tempo_bonus);
  any |= extract_int_array(json, "piece_value_mg", ep.piece_value_mg);
  any |= extract_int_array(json, "piece_value_eg", ep.piece_value_eg);
  any |= extract_int(json, "doubled_pawn_penalty", ep.doubled_pawn_penalty);
  any |= extract_int(json, "isolated_pawn_penalty", ep.isolated_pawn_penalty);
  any |= extract_int(json, "backward_pawn_penalty", ep.backward_pawn_penalty);
  any |= extract_int_array(json, "connected_bonus", ep.connected_bonus);
  any |= extract_int_array(json, "passed_pawn_bonus_mg", ep.passed_pawn_bonus_mg);
  any |= extract_int_array(json, "passed_pawn_bonus_eg", ep.passed_pawn_bonus_eg);
  any |= extract_int(json, "passed_pawn_free_advance", ep.passed_pawn_free_advance);
  any |= extract_int(json, "passed_pawn_file_penalty", ep.passed_pawn_file_penalty);
  any |= extract_int(json, "passed_pawn_king_proximity", ep.passed_pawn_king_proximity);
  any |= extract_int(json, "rook_behind_passer_mg", ep.rook_behind_passer_mg);
  any |= extract_int(json, "rook_behind_passer_eg", ep.rook_behind_passer_eg);
  any |= extract_int(json, "rook_open_file", ep.rook_open_file);
  any |= extract_int(json, "rook_semi_open_file", ep.rook_semi_open_file);
  any |= extract_int(json, "knight_outpost_bonus", ep.knight_outpost_bonus);
  any |= extract_int(json, "bishop_outpost_bonus", ep.bishop_outpost_bonus);
  any |= extract_int(json, "pawn_shield_bonus", ep.pawn_shield_bonus);
  any |= extract_int(json, "king_castle_bonus", ep.king_castle_bonus);
  any |= extract_int(json, "king_attack_count_weight", ep.king_attack_count_weight);
  any |= extract_int(json, "king_weak_sq_weight", ep.king_weak_sq_weight);
  any |= extract_int(json, "king_open_file_weight", ep.king_open_file_weight);
  any |= extract_int(json, "king_no_queen_divisor", ep.king_no_queen_divisor);
  any |= extract_int_array(json, "king_attacker_weight", ep.king_attacker_weight);
  any |= extract_int_array(json, "safe_check_bonus", ep.safe_check_bonus);
  any |= extract_int_array(json, "threat_by_minor", ep.threat_by_minor);
  any |= extract_int_array(json, "threat_by_rook", ep.threat_by_rook);
  any |= extract_int(json, "hanging_penalty", ep.hanging_penalty);
  any |= extract_int(json, "safe_pawn_threat", ep.safe_pawn_threat);
  any |= extract_int(json, "restricted_piece", ep.restricted_piece);
  any |= extract_int(json, "minor_behind_pawn", ep.minor_behind_pawn);
  any |= extract_int(json, "bishop_pawns_penalty", ep.bishop_pawns_penalty);
  any |= extract_int(json, "long_diagonal_bishop", ep.long_diagonal_bishop);
  any |= extract_int(json, "trapped_rook", ep.trapped_rook);
  any |= extract_int(json, "rook_on_queen_file", ep.rook_on_queen_file);
  any |= extract_int(json, "king_protector", ep.king_protector);
  any |= extract_int(json, "center_control_weight", ep.center_control_weight);
  any |= extract_int(json, "enemy_territory_weight", ep.enemy_territory_weight);
  any |= extract_int(json, "opposition_bonus", ep.opposition_bonus);
  any |= extract_int(json, "endgame_mat_threshold", ep.endgame_mat_threshold);
  any |= extract_int(json, "initiative_pawn_weight", ep.initiative_pawn_weight);
  any |= extract_int(json, "initiative_both_flanks", ep.initiative_both_flanks);
  any |= extract_int(json, "initiative_offset", ep.initiative_offset);

  return any;
}

}  // namespace aurora
