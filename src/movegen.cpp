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
  Tactical   // captures, en passant and queen promotions only
};

constexpr bool wants_captures(GenType type) { return type != GenType::Quiets; }
constexpr bool wants_quiets(GenType type) {
  return type == GenType::Quiets || type == GenType::All;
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
  moves.push(make_move(from, to, moved, captured, PieceType::Queen));
  if constexpr (Type != GenType::Tactical) {
    moves.push(make_move(from, to, moved, captured, PieceType::Rook));
    moves.push(make_move(from, to, moved, captured, PieceType::Bishop));
    moves.push(make_move(from, to, moved, captured, PieceType::Knight));
  }
}

// Every pawn move except en passant, which has its own legality rules.
template <GenType Type, Color Us>
void generate_pawn_moves(const Position& position, MoveList& moves, const LegalMask& mask) {
  constexpr bool white = Us == Color::White;
  constexpr Color them = white ? Color::Black : Color::White;
  constexpr Piece moved = white ? Piece::WhitePawn : Piece::BlackPawn;
  constexpr Bitboard last_rank = white ? Rank8Mask : Rank1Mask;
  constexpr Bitboard start_rank = white ? (Rank1Mask << 8) : (Rank8Mask >> 8);

  const Bitboard enemies = position.occ(them);
  const Bitboard empty = ~position.occ_all();

  Bitboard pawns = position.pieces(Us, PieceType::Pawn);
  while (pawns) {
    const int from = pop_lsb(pawns);
    const Square from_sq = static_cast<Square>(from);
    const Bitboard from_bb = 1ULL << from;
    const Bitboard allowed = mask.allowed(from);

    if constexpr (wants_captures(Type)) {
      Bitboard targets = attacks::PawnAtt[static_cast<int>(Us)][from] & enemies & allowed;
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
      continue;
    }
    const Square push_sq = static_cast<Square>(white ? from + 8 : from - 8);
    if (push & last_rank) {
      if constexpr (Type != GenType::Captures) {
        if (push & allowed) {
          push_promotions<Type>(moves, from_sq, push_sq, moved, Piece::None);
        }
      }
      continue;
    }
    if constexpr (wants_quiets(Type)) {
      if (push & allowed) {
        moves.push(make_move(from_sq, push_sq, moved));
      }
      if (from_bb & start_rank) {
        const Bitboard twice = (white ? shift_north(push) : shift_south(push)) & empty;
        if (twice & allowed) {
          moves.push(make_move(from_sq,
                               static_cast<Square>(white ? from + 16 : from - 16),
                               moved,
                               Piece::None,
                               PieceType::None,
                               MoveFlags::DoublePush));
        }
      }
    }
  }
}

inline void push_targets(const Position& position, MoveList& moves, int from, Piece moved,
                         Bitboard targets) {
  while (targets) {
    const Square to = static_cast<Square>(pop_lsb(targets));
    moves.push(make_move(static_cast<Square>(from), to, moved, position.piece_on(to)));
  }
}

template <GenType Type>
Bitboard target_squares(const Position& position, Color us) {
  if constexpr (Type == GenType::All) {
    return ~position.occ(us);
  } else if constexpr (Type == GenType::Quiets) {
    return ~position.occ_all();
  } else {
    return position.occ(opposite(us));
  }
}

template <GenType Type, Color Us>
void generate_piece_moves(const Position& position, MoveList& moves, const LegalMask& mask) {
  const Bitboard occ = position.occ_all();
  const Bitboard squares = target_squares<Type>(position, Us);

  const auto generate = [&](PieceType type, auto attacks_from) {
    const Piece moved = make_piece(Us, type);
    Bitboard pieces = position.pieces(Us, type);
    while (pieces) {
      const int from = pop_lsb(pieces);
      push_targets(position, moves, from, moved,
                   attacks_from(from) & squares & mask.allowed(from));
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
    push_targets(position, moves, from, make_piece(Us, PieceType::King),
                 attacks::KingAtt[from] & target_squares<Type>(position, Us));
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

// Pieces of `us` that shield their own king from an enemy slider.
Bitboard pinned_pieces(const Position& position, Color us, int king_sq) {
  const Color them = opposite(us);
  const Bitboard queens = position.pieces(them, PieceType::Queen);
  // Sliders that would attack the king if our pieces were not in the way.
  const Bitboard enemies = position.occ(them);
  Bitboard snipers =
      (magic::rookAttacks(king_sq, enemies) & (position.pieces(them, PieceType::Rook) | queens)) |
      (magic::bishopAttacks(king_sq, enemies) & (position.pieces(them, PieceType::Bishop) | queens));

  Bitboard pinned = 0;
  while (snipers) {
    const Bitboard blockers = BetweenBB[king_sq][pop_lsb(snipers)] & position.occ_all();
    if (blockers && !(blockers & (blockers - 1))) {
      pinned |= blockers;
    }
  }
  return pinned;
}

// En passant removes two pawns from a line at once, so test the resulting board.
bool en_passant_is_legal(const Position& position, Color us, Move move, Square king_sq) {
  const Square to = to_square(move);
  const Bitboard captured = square_bb(ep_captured_square(us, to));
  const Bitboard occ =
      (position.occ_all() & ~square_bb(from_square(move)) & ~captured) | square_bb(to);
  return (position.attackersTo(king_sq, opposite(us), occ) & ~captured) == 0;
}

template <GenType Type, Color Us>
void generate_legal(const Position& position, MoveList& moves) {
  constexpr Color them = Us == Color::White ? Color::Black : Color::White;
  const Square king_sq = position.king_square(Us);
  const int king = square_index(king_sq);
  const Bitboard checkers = position.attackersTo(king_sq, them);

  // The king must not shield squares behind it from a slider it steps away from.
  const Bitboard occ_without_king = position.occ_all() & ~square_bb(king_sq);
  Bitboard king_targets = attacks::KingAtt[king] & target_squares<Type>(position, Us);
  while (king_targets) {
    const Square to = static_cast<Square>(pop_lsb(king_targets));
    if (!position.isSquareAttacked(to, them, occ_without_king)) {
      moves.push(make_move(king_sq, to, make_piece(Us, PieceType::King), position.piece_on(to)));
    }
  }

  if (checkers & (checkers - 1)) {
    return;  // Double check: only the king can move.
  }

  LegalMask mask;
  mask.king_sq = king;
  mask.pinned = pinned_pieces(position, Us, king) & position.occ(Us);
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
        if (!position.isSquareAttacked(path.passes_over, them) &&
            !position.isSquareAttacked(path.to, them)) {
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

}  // namespace aurora
