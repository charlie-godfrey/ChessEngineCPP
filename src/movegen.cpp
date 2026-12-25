#include "movegen.h"

#include "attacks.h"
#include "magic.h"

#include <cstdint>

namespace aurora {

namespace {

constexpr std::uint8_t CastleWK = 1;
constexpr std::uint8_t CastleWQ = 2;
constexpr std::uint8_t CastleBK = 4;
constexpr std::uint8_t CastleBQ = 8;

constexpr Bitboard kAllSquares = ~0ULL;

// Which moves a generator call should produce.
enum class GenType {
  Captures,  // captures, capture-promotions and en passant
  Quiets,    // everything else, including push-promotions and castling
  All,
  Tactical,  // captures, en passant and queen promotions only
  Noisy,     // every capture and capture-promotion, and queen promotions
  Rest       // exactly what Noisy leaves out
};

constexpr bool wants_captures(GenType type) {
  return type != GenType::Quiets && type != GenType::Rest;
}
constexpr bool wants_quiets(GenType type) {
  return type == GenType::Quiets || type == GenType::All || type == GenType::Rest;
}

// Restrictions that turn pseudo-legal generation into legal generation. The
// defaults restrict nothing.
struct LegalMask {
  Bitboard targets = kAllSquares;  // squares that resolve a check
  Bitboard pinned = 0;
  int king_sq = 0;

  Bitboard allowed(int from) const {
    return (pinned >> from) & 1ULL ? targets & LineBB[king_sq][from] : targets;
  }
};

template <GenType Type>
void push_promotions(MoveList& moves, Square from, Square to, Piece moved, Piece captured) {
  if constexpr (Type != GenType::Rest) {
    moves.push(make_move(from, to, moved, captured, PieceType::Queen));
  }
  if (Type != GenType::Tactical && (Type != GenType::Noisy || captured != Piece::None)) {
    moves.push(make_move(from, to, moved, captured, PieceType::Rook));
    moves.push(make_move(from, to, moved, captured, PieceType::Bishop));
    moves.push(make_move(from, to, moved, captured, PieceType::Knight));
  }
}

constexpr Bitboard kRank2 = Rank1Mask << 8;
constexpr Bitboard kRank3 = Rank1Mask << 16;
constexpr Bitboard kRank6 = Rank8Mask >> 16;
constexpr Bitboard kRank7 = Rank8Mask >> 8;

constexpr Move kNoCapture = static_cast<Move>(Piece::None) << CapturedShift;

// Quiet moves whose origin is `delta` squares behind each target.
inline void push_shifted(MoveList& moves, Bitboard targets, int delta, Move base) {
  while (targets) {
    const int to = pop_lsb(targets);
    moves.push(base | kNoCapture | static_cast<Move>(to - delta) |
               (static_cast<Move>(to) << ToShift));
  }
}

inline void push_shifted_captures(const Position& position, MoveList& moves, Bitboard targets,
                                  int delta, Move base) {
  while (targets) {
    const int to = pop_lsb(targets);
    moves.push(base | static_cast<Move>(to - delta) | (static_cast<Move>(to) << ToShift) |
               (static_cast<Move>(position.piece_on(static_cast<Square>(to))) << CapturedShift));
  }
}

// One pawn at a time; only used for pinned pawns, which may move along the pin.
template <GenType Type, Color Us>
void generate_single_pawn(const Position& position, MoveList& moves, int from, Bitboard allowed) {
  constexpr bool white = Us == Color::White;
  constexpr Color them = white ? Color::Black : Color::White;
  constexpr Piece moved = white ? Piece::WhitePawn : Piece::BlackPawn;
  constexpr Bitboard last_rank = white ? Rank8Mask : Rank1Mask;
  constexpr Bitboard start_rank = white ? kRank2 : kRank7;
  const Bitboard empty = ~position.occ_all();
  const Square from_sq = static_cast<Square>(from);
  const Bitboard from_bb = 1ULL << from;

  if constexpr (wants_captures(Type)) {
    Bitboard targets = attacks::PawnAtt[static_cast<int>(Us)][from] & position.occ(them) & allowed;
    while (targets) {
      const Square to = static_cast<Square>(pop_lsb(targets));
      const Piece captured = position.piece_on(to);
      if (square_bb(to) & last_rank) {
        push_promotions<Type>(moves, from_sq, to, moved, captured);
      } else {
        moves.push(make_move(from_sq, to, moved, captured));
      }
    }
  }
  const Bitboard push = (white ? shift_north(from_bb) : shift_south(from_bb)) & empty;
  if (!push) {
    return;
  }
  const Square push_sq = static_cast<Square>(white ? from + 8 : from - 8);
  if (push & last_rank) {
    if constexpr (Type != GenType::Captures) {
      if (push & allowed) {
        push_promotions<Type>(moves, from_sq, push_sq, moved, Piece::None);
      }
    }
    return;
  }
  if constexpr (wants_quiets(Type)) {
    if (push & allowed) {
      moves.push(make_move(from_sq, push_sq, moved));
    }
    if (from_bb & start_rank) {
      const Bitboard twice = (white ? shift_north(push) : shift_south(push)) & empty;
      if (twice & allowed) {
        moves.push(make_move(from_sq, static_cast<Square>(white ? from + 16 : from - 16), moved,
                             Piece::None, PieceType::None, MoveFlags::DoublePush));
      }
    }
  }
}

// Every pawn move except en passant, which has its own legality rules. Unpinned
// pawns are generated a whole set at a time.
template <GenType Type, Color Us>
void generate_pawn_moves(const Position& position, MoveList& moves, const LegalMask& mask) {
  constexpr bool white = Us == Color::White;
  constexpr Color them = white ? Color::Black : Color::White;
  constexpr Piece moved = white ? Piece::WhitePawn : Piece::BlackPawn;
  constexpr int up = white ? 8 : -8;
  constexpr Bitboard about_to_promote = white ? kRank7 : kRank2;
  constexpr Bitboard after_one_push = white ? kRank3 : kRank6;
  constexpr Move base = static_cast<Move>(moved) << MovedShift;
  const auto forward = [](Bitboard bb) { return white ? bb << 8 : bb >> 8; };
  // Captures towards the a-file and towards the h-file.
  const auto west = [](Bitboard bb) { return white ? (bb & ~FileAMask) << 7 : (bb & ~FileAMask) >> 9; };
  const auto east = [](Bitboard bb) { return white ? (bb & ~FileHMask) << 9 : (bb & ~FileHMask) >> 7; };
  constexpr int west_delta = white ? 7 : -9;
  constexpr int east_delta = white ? 9 : -7;

  const Bitboard all_pawns = position.pieces(moved);
  const Bitboard pawns = all_pawns & ~mask.pinned;
  const Bitboard empty = ~position.occ_all();
  const Bitboard enemies = position.occ(them) & mask.targets;
  const Bitboard normal = pawns & ~about_to_promote;
  const Bitboard promoting = pawns & about_to_promote;

  if constexpr (wants_captures(Type)) {
    push_shifted_captures(position, moves, west(normal) & enemies, west_delta, base);
    push_shifted_captures(position, moves, east(normal) & enemies, east_delta, base);
    if (promoting) {
      Bitboard targets = west(promoting) & enemies;
      while (targets) {
        const int to = pop_lsb(targets);
        push_promotions<Type>(moves, static_cast<Square>(to - west_delta), static_cast<Square>(to),
                              moved, position.piece_on(static_cast<Square>(to)));
      }
      targets = east(promoting) & enemies;
      while (targets) {
        const int to = pop_lsb(targets);
        push_promotions<Type>(moves, static_cast<Square>(to - east_delta), static_cast<Square>(to),
                              moved, position.piece_on(static_cast<Square>(to)));
      }
    }
  }
  if constexpr (Type != GenType::Captures) {
    if (promoting) {
      Bitboard targets = forward(promoting) & empty & mask.targets;
      while (targets) {
        const int to = pop_lsb(targets);
        push_promotions<Type>(moves, static_cast<Square>(to - up), static_cast<Square>(to), moved,
                              Piece::None);
      }
    }
  }
  if constexpr (wants_quiets(Type)) {
    const Bitboard single = forward(normal) & empty;
    const Bitboard twice = forward(single & after_one_push) & empty & mask.targets;
    push_shifted(moves, single & mask.targets, up, base);
    push_shifted(moves, twice, 2 * up,
                 base | (static_cast<Move>(MoveFlags::DoublePush) << FlagsShift));
  }

  Bitboard pinned = all_pawns & mask.pinned;
  while (pinned) {
    const int from = pop_lsb(pinned);
    generate_single_pawn<Type, Us>(position, moves, from, mask.allowed(from));
  }
}

// Moves from one square to each target; captures look up what they take.
template <GenType Type>
inline void push_targets(const Position& position, MoveList& moves, int from, Piece moved,
                         Bitboard targets, Bitboard enemies) {
  const Move base = static_cast<Move>(from) | (static_cast<Move>(moved) << MovedShift);
  if constexpr (wants_captures(Type)) {
    Bitboard captures = targets & enemies;
    while (captures) {
      const int to = pop_lsb(captures);
      moves.push(base | (static_cast<Move>(to) << ToShift) |
                 (static_cast<Move>(position.piece_on(static_cast<Square>(to))) << CapturedShift));
    }
  }
  if constexpr (wants_quiets(Type)) {
    Bitboard quiets = targets & ~enemies;
    while (quiets) {
      moves.push(base | kNoCapture | (static_cast<Move>(pop_lsb(quiets)) << ToShift));
    }
  }
}

template <GenType Type>
Bitboard target_squares(const Position& position, Color us) {
  if constexpr (Type == GenType::All) {
    return ~position.occ(us);
  } else if constexpr (wants_quiets(Type)) {
    return ~position.occ_all();
  } else {
    return position.occ(opposite(us));
  }
}

template <GenType Type, Color Us>
void generate_piece_moves(const Position& position, MoveList& moves, const LegalMask& mask) {
  constexpr Color them = Us == Color::White ? Color::Black : Color::White;
  const Bitboard occ = position.occ_all();
  const Bitboard squares = target_squares<Type>(position, Us) & mask.targets;
  const Bitboard enemies = position.occ(them);

  const auto generate = [&](PieceType type, auto attacks_from) {
    const Piece moved = make_piece(Us, type);
    const Bitboard all = position.pieces(moved);
    Bitboard pieces = all & ~mask.pinned;
    while (pieces) {
      const int from = pop_lsb(pieces);
      push_targets<Type>(position, moves, from, moved, attacks_from(from) & squares, enemies);
    }
    // A pinned knight can never move.
    if (type != PieceType::Knight) {
      Bitboard pinned = all & mask.pinned;
      while (pinned) {
        const int from = pop_lsb(pinned);
        push_targets<Type>(position, moves, from, moved,
                           attacks_from(from) & squares & LineBB[mask.king_sq][from], enemies);
      }
    }
  };

  generate(PieceType::Knight, [](int sq) { return attacks::KnightAtt[sq]; });
  generate(PieceType::Bishop, [occ](int sq) { return magic::bishopAttacks(sq, occ); });
  generate(PieceType::Rook, [occ](int sq) { return magic::rookAttacks(sq, occ); });
  generate(PieceType::Queen, [occ](int sq) { return magic::queenAttacks(sq, occ); });
}

constexpr Square ep_captured_square(Color us, Square ep) {
  return static_cast<Square>(square_index(ep) + (us == Color::White ? -8 : 8));
}

// Calls `fn(move)` for each pseudo-legal en passant capture.
template <typename Fn>
void for_each_en_passant(const Position& position, Color us, Fn&& fn) {
  const Square ep = position.ep_square();
  if (ep == Square::None) {
    return;
  }
  const Color them = opposite(us);
  Bitboard pawns = attacks::PawnAtt[static_cast<int>(them)][square_index(ep)]
                 & position.pieces(us, PieceType::Pawn);
  while (pawns) {
    fn(make_move(static_cast<Square>(pop_lsb(pawns)),
                 ep,
                 make_piece(us, PieceType::Pawn),
                 make_piece(them, PieceType::Pawn),
                 PieceType::None,
                 MoveFlags::EnPassant));
  }
}

struct CastlePath {
  std::uint8_t right;
  Square from;
  Square to;
  Bitboard must_be_empty;
  Square passes_over;
};

constexpr Bitboard squares_bb(Square a, Square b) { return square_bb(a) | square_bb(b); }

constexpr CastlePath kCastlePaths[2][2] = {
  {{CastleWK, Square::E1, Square::G1, squares_bb(Square::F1, Square::G1), Square::F1},
   {CastleWQ, Square::E1, Square::C1,
    squares_bb(Square::B1, Square::C1) | square_bb(Square::D1), Square::D1}},
  {{CastleBK, Square::E8, Square::G8, squares_bb(Square::F8, Square::G8), Square::F8},
   {CastleBQ, Square::E8, Square::C8,
    squares_bb(Square::B8, Square::C8) | square_bb(Square::D8), Square::D8}},
};

// Calls `fn(move, path)` for each castling move with its right and empty path.
template <typename Fn>
void for_each_castle(const Position& position, Color us, Fn&& fn) {
  for (const CastlePath& path : kCastlePaths[static_cast<int>(us)]) {
    if ((position.castling_rights() & path.right) &&
        !(position.occ_all() & path.must_be_empty)) {
      fn(make_move(path.from, path.to, make_piece(us, PieceType::King), Piece::None,
                   PieceType::None, MoveFlags::Castle),
         path);
    }
  }
}

template <GenType Type, Color Us>
void generate_pseudo(const Position& position, MoveList& moves) {
  const LegalMask unrestricted;
  generate_pawn_moves<Type, Us>(position, moves, unrestricted);
  if constexpr (wants_captures(Type)) {
    for_each_en_passant(position, Us, [&](Move move) { moves.push(move); });
  }
  generate_piece_moves<Type, Us>(position, moves, unrestricted);

  const Bitboard king = position.pieces(Us, PieceType::King);
  if (king) {
    const int from = lsb_index(king);
    push_targets<Type>(position, moves, from, make_piece(Us, PieceType::King),
                       attacks::KingAtt[from] & target_squares<Type>(position, Us),
                       position.occ(opposite(Us)));
  }
  if constexpr (wants_quiets(Type)) {
    for_each_castle(position, Us, [&](Move move, const CastlePath&) { moves.push(move); });
  }
}

template <GenType Type>
void generate_pseudo(const Position& position, MoveList& moves) {
  if (position.side_to_move() == Color::White) {
    generate_pseudo<Type, Color::White>(position, moves);
  } else {
    generate_pseudo<Type, Color::Black>(position, moves);
  }
}

// En passant removes two pawns from a line at once, so test the resulting board.
bool en_passant_is_legal(const Position& position, Color us, Move move, Square king_sq) {
  const Square to = to_square(move);
  const Bitboard captured = square_bb(ep_captured_square(us, to));
  const Bitboard occ =
      (position.occ_all() & ~square_bb(from_square(move)) & ~captured) | square_bb(to);
  return (position.attackersTo(king_sq, opposite(us), occ) & ~captured) == 0;
}

// The enemy pieces that attack squares, gathered once per generation.
template <Color Us>
struct Threats {
  static constexpr Color them = Us == Color::White ? Color::Black : Color::White;
  Bitboard knights, pawns, king, diagonal, straight;

  explicit Threats(const Position& position)
      : knights(position.pieces(them, PieceType::Knight)),
        pawns(position.pieces(them, PieceType::Pawn)),
        king(position.pieces(them, PieceType::King)),
        diagonal(position.pieces(them, PieceType::Bishop) | position.pieces(them, PieceType::Queen)),
        straight(position.pieces(them, PieceType::Rook) | position.pieces(them, PieceType::Queen)) {}

  // Whether an enemy slider attacks the square. Sliders are looked up only when
  // one shares a line with it.
  bool slides_to(int sq, Bitboard occ) const {
    return ((magic::BishopRays[sq] & diagonal) && (magic::bishopAttacks(sq, occ) & diagonal)) ||
           ((magic::RookRays[sq] & straight) && (magic::rookAttacks(sq, occ) & straight));
  }
};

template <GenType Type, Color Us>
void generate_legal(const Position& position, MoveList& moves) {
  constexpr Color them = Us == Color::White ? Color::Black : Color::White;
  const Square king_sq = position.king_square(Us);
  const int king = square_index(king_sq);
  const Bitboard occ = position.occ_all();
  const Threats<Us> threats(position);

  // Squares the enemy pawns, knights and king attack, all at once.
  Bitboard leaper_attacks = threats.king ? attacks::KingAtt[lsb_index(threats.king)] : 0;
  if constexpr (Us == Color::White) {
    leaper_attacks |= ((threats.pawns & ~FileAMask) >> 9) | ((threats.pawns & ~FileHMask) >> 7);
  } else {
    leaper_attacks |= ((threats.pawns & ~FileAMask) << 7) | ((threats.pawns & ~FileHMask) << 9);
  }
  for (Bitboard knights = threats.knights; knights;) {
    leaper_attacks |= attacks::KnightAtt[pop_lsb(knights)];
  }

  // The king must not shield squares behind it from a slider it steps away from.
  const Bitboard occ_without_king = occ & ~square_bb(king_sq);
  const Move king_base =
      static_cast<Move>(king) | (static_cast<Move>(make_piece(Us, PieceType::King)) << MovedShift);
  Bitboard king_targets =
      attacks::KingAtt[king] & target_squares<Type>(position, Us) & ~leaper_attacks;
  while (king_targets) {
    const int to = pop_lsb(king_targets);
    if (!threats.slides_to(to, occ_without_king)) {
      moves.push(king_base | (static_cast<Move>(to) << ToShift) |
                 (static_cast<Move>(position.piece_on(static_cast<Square>(to))) << CapturedShift));
    }
  }

  // Checkers and pinned pieces. A slider that sees the king through enemy pieces
  // alone either checks it, pins the one piece of ours in between, or neither.
  Bitboard checkers = (attacks::KnightAtt[king] & threats.knights) |
                      (attacks::PawnAtt[static_cast<int>(Us)][king] & threats.pawns);
  Bitboard pinned = 0;
  const Bitboard lined_up = (magic::BishopRays[king] & threats.diagonal) |
                            (magic::RookRays[king] & threats.straight);
  if (lined_up) {
    const Bitboard enemies = position.occ(them);
    Bitboard snipers = (magic::bishopAttacks(king, enemies) & threats.diagonal) |
                       (magic::rookAttacks(king, enemies) & threats.straight);
    while (snipers) {
      const int sniper = pop_lsb(snipers);
      const Bitboard blockers = BetweenBB[king][sniper] & occ;
      if (!blockers) {
        checkers |= 1ULL << sniper;
      } else if (!(blockers & (blockers - 1))) {
        pinned |= blockers;
      }
    }
  }

  if (checkers & (checkers - 1)) {
    return;  // Double check: only the king can move.
  }

  LegalMask mask;
  mask.king_sq = king;
  mask.pinned = pinned & position.occ(Us);
  if (checkers) {
    // Capture the checker or block it. BetweenBB is empty for non-sliders that
    // do not share a line, and for adjacent pieces.
    mask.targets = checkers | BetweenBB[king][lsb_index(checkers)];
  }

  generate_pawn_moves<Type, Us>(position, moves, mask);
  generate_piece_moves<Type, Us>(position, moves, mask);

  if constexpr (wants_captures(Type)) {
    for_each_en_passant(position, Us, [&](Move move) {
      if (en_passant_is_legal(position, Us, move, king_sq)) {
        moves.push(move);
      }
    });
  }

  if constexpr (wants_quiets(Type)) {
    if (!checkers) {
      for_each_castle(position, Us, [&](Move move, const CastlePath& path) {
        const Bitboard path_squares = square_bb(path.passes_over) | square_bb(path.to);
        if (!(path_squares & leaper_attacks) &&
            !threats.slides_to(square_index(path.passes_over), occ) &&
            !threats.slides_to(square_index(path.to), occ)) {
          moves.push(move);
        }
      });
    }
  }
}

template <GenType Type>
void generate_legal(const Position& position, MoveList& moves) {
  moves.clear();
  if (position.side_to_move() == Color::White) {
    generate_legal<Type, Color::White>(position, moves);
  } else {
    generate_legal<Type, Color::Black>(position, moves);
  }
}

}  // namespace

void generateCaptures(const Position& position, MoveList& moves) {
  generate_pseudo<GenType::Captures>(position, moves);
}

void generateQuiets(const Position& position, MoveList& moves) {
  generate_pseudo<GenType::Quiets>(position, moves);
}

void generateMoves(const Position& position, MoveList& moves) {
  moves.clear();
  generate_pseudo<GenType::All>(position, moves);
}

void generateLegalMoves(const Position& position, MoveList& moves) {
  generate_legal<GenType::All>(position, moves);
}

void generateLegalTacticalMoves(const Position& position, MoveList& moves) {
  generate_legal<GenType::Tactical>(position, moves);
}

void generateLegalNoisyMoves(const Position& position, MoveList& moves) {
  generate_legal<GenType::Noisy>(position, moves);
}

void generateLegalQuietMoves(const Position& position, MoveList& moves) {
  generate_legal<GenType::Rest>(position, moves);
}

bool isLegalMove(const Position& position, Move move) {
  const Color us = position.side_to_move();
  const Color them = opposite(us);
  const Square from = from_square(move);
  const Square to = to_square(move);
  const Piece moved = moved_piece(move);
  const Piece captured = captured_piece(move);
  const PieceType promotion = promotion_piece(move);
  const MoveFlags flags = move_flags(move);
  if (static_cast<int>(moved) >= static_cast<int>(Piece::None) || color_of(moved) != us ||
      position.piece_on(from) != moved ||
      move != make_move(from, to, moved, captured, promotion, flags)) {
    return false;
  }
  const Bitboard to_bb = square_bb(to);
  const Bitboard occ = position.occ_all();
  const Square king_sq = position.king_square(us);
  const int from_idx = square_index(from);
  const int to_idx = square_index(to);
  const PieceType type = piece_type_of(moved);

  if (flags == MoveFlags::EnPassant) {
    return type == PieceType::Pawn && promotion == PieceType::None &&
           to == position.ep_square() && captured == make_piece(them, PieceType::Pawn) &&
           (attacks::PawnAtt[static_cast<int>(us)][from_idx] & to_bb) &&
           en_passant_is_legal(position, us, move, king_sq);
  }
  if (flags == MoveFlags::Castle) {
    bool legal = false;
    for_each_castle(position, us, [&](Move castle, const CastlePath& path) {
      legal |= castle == move && !position.isSquareAttacked(from, them, occ) &&
               !position.isSquareAttacked(path.passes_over, them, occ) &&
               !position.isSquareAttacked(path.to, them, occ);
    });
    return legal;
  }

  if (position.piece_on(to) != captured || (captured != Piece::None && color_of(captured) != them)) {
    return false;
  }
  if (type == PieceType::Pawn) {
    const bool white = us == Color::White;
    const bool promotes = (to_bb & (white ? Rank8Mask : Rank1Mask)) != 0;
    if (promotes != (promotion != PieceType::None) ||
        (promotes && static_cast<int>(promotion) >= static_cast<int>(PieceType::King))) {
      return false;
    }
    const int up = white ? 8 : -8;
    if (flags == MoveFlags::DoublePush) {
      if (captured != Piece::None || to_idx != from_idx + 2 * up ||
          !(square_bb(from) & (white ? kRank2 : kRank7)) || ((occ >> (from_idx + up)) & 1)) {
        return false;
      }
    } else if (flags != MoveFlags::None) {
      return false;
    } else if (captured == Piece::None ? to_idx != from_idx + up
                                       : !(attacks::PawnAtt[static_cast<int>(us)][from_idx] & to_bb)) {
      return false;
    }
  } else {
    if (flags != MoveFlags::None || promotion != PieceType::None) {
      return false;
    }
    Bitboard reach = 0;
    switch (type) {
      case PieceType::Knight: reach = attacks::KnightAtt[from_idx]; break;
      case PieceType::Bishop: reach = magic::bishopAttacks(from_idx, occ); break;
      case PieceType::Rook: reach = magic::rookAttacks(from_idx, occ); break;
      case PieceType::Queen: reach = magic::queenAttacks(from_idx, occ); break;
      default: reach = attacks::KingAtt[from_idx]; break;
    }
    if (!(reach & to_bb)) {
      return false;
    }
    if (type == PieceType::King) {
      return !position.isSquareAttacked(to, them, occ & ~square_bb(from));
    }
  }
  // The king must be safe once the piece has moved, except from what it took.
  return (position.attackersTo(king_sq, them, (occ & ~square_bb(from)) | to_bb) & ~to_bb) == 0;
}

bool givesCheck(const Position& position, Move move) {
  const Color us = position.side_to_move();
  const Square from = from_square(move);
  const Square to = to_square(move);
  const int king = square_index(position.king_square(opposite(us)));
  const Bitboard king_bb = 1ULL << king;
  const int to_idx = square_index(to);

  Bitboard occ = (position.occ_all() & ~square_bb(from)) | square_bb(to);
  Bitboard rooks = position.pieces(us, PieceType::Rook);
  if (any_flag(move_flags(move), MoveFlags::EnPassant)) {
    occ &= ~square_bb(ep_captured_square(us, to));
  } else if (any_flag(move_flags(move), MoveFlags::Castle)) {
    const bool king_side = to_idx > square_index(from);
    const Bitboard rook_from = 1ULL << (king_side ? to_idx + 1 : to_idx - 2);
    const Bitboard rook_to = 1ULL << (king_side ? to_idx - 1 : to_idx + 1);
    occ = (occ & ~rook_from) | rook_to;
    rooks = (rooks & ~rook_from) | rook_to;
  }

  const PieceType promotion = promotion_piece(move);
  const PieceType placed =
      promotion != PieceType::None ? promotion : piece_type_of(moved_piece(move));
  switch (placed) {
    case PieceType::Pawn:
      if (attacks::PawnAtt[static_cast<int>(us)][to_idx] & king_bb) return true;
      break;
    case PieceType::Knight:
      if (attacks::KnightAtt[to_idx] & king_bb) return true;
      break;
    case PieceType::Bishop:
      if (magic::bishopAttacks(to_idx, occ) & king_bb) return true;
      break;
    case PieceType::Rook:
      if (magic::rookAttacks(to_idx, occ) & king_bb) return true;
      break;
    case PieceType::Queen:
      if (magic::queenAttacks(to_idx, occ) & king_bb) return true;
      break;
    default:
      break;
  }

  // Discovered checks, and the rook when castling.
  const Bitboard stayed = ~square_bb(from);
  const Bitboard queens = position.pieces(us, PieceType::Queen);
  return (magic::bishopAttacks(king, occ) &
          (position.pieces(us, PieceType::Bishop) | queens) & stayed) ||
         (magic::rookAttacks(king, occ) & (rooks | queens) & stayed);
}

void CheckSquares::find(const Position& position) {
  const Color us = position.side_to_move();
  king_ = square_index(position.king_square(opposite(us)));
  const Bitboard occ = position.occ_all();
  const Bitboard queens = position.pieces(us, PieceType::Queen);
  squares_[static_cast<int>(PieceType::Pawn)] =
      attacks::PawnAtt[static_cast<int>(opposite(us))][king_];
  squares_[static_cast<int>(PieceType::Knight)] = attacks::KnightAtt[king_];
  const Bitboard diagonal = magic::bishopAttacks(king_, occ);
  const Bitboard straight = magic::rookAttacks(king_, occ);
  squares_[static_cast<int>(PieceType::Bishop)] = diagonal;
  squares_[static_cast<int>(PieceType::Rook)] = straight;
  squares_[static_cast<int>(PieceType::Queen)] = diagonal | straight;
  squares_[static_cast<int>(PieceType::King)] = 0;
  blockers_ = 0;
  Bitboard snipers =
      (magic::BishopRays[king_] & (position.pieces(us, PieceType::Bishop) | queens)) |
      (magic::RookRays[king_] & (position.pieces(us, PieceType::Rook) | queens));
  while (snipers) {
    const Bitboard between = BetweenBB[king_][pop_lsb(snipers)] & occ;
    if (between && !(between & (between - 1))) blockers_ |= between;
  }
}

}  // namespace aurora
