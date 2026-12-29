#include "position.h"

#include "attacks.h"
#include "bitboard.h"
#include "magic.h"
#include "makemove.h"

#include <string>
#include <utility>

namespace aurora {

namespace {

constexpr char piece_to_char(Piece piece) {
  switch (piece) {
    case Piece::WhitePawn: return 'P';
    case Piece::WhiteKnight: return 'N';
    case Piece::WhiteBishop: return 'B';
    case Piece::WhiteRook: return 'R';
    case Piece::WhiteQueen: return 'Q';
    case Piece::WhiteKing: return 'K';
    case Piece::BlackPawn: return 'p';
    case Piece::BlackKnight: return 'n';
    case Piece::BlackBishop: return 'b';
    case Piece::BlackRook: return 'r';
    case Piece::BlackQueen: return 'q';
    case Piece::BlackKing: return 'k';
    default: return '.';
  }
}

constexpr Piece piece_from_char(char c) {
  switch (c) {
    case 'P': return Piece::WhitePawn;
    case 'N': return Piece::WhiteKnight;
    case 'B': return Piece::WhiteBishop;
    case 'R': return Piece::WhiteRook;
    case 'Q': return Piece::WhiteQueen;
    case 'K': return Piece::WhiteKing;
    case 'p': return Piece::BlackPawn;
    case 'n': return Piece::BlackKnight;
    case 'b': return Piece::BlackBishop;
    case 'r': return Piece::BlackRook;
    case 'q': return Piece::BlackQueen;
    case 'k': return Piece::BlackKing;
    default: return Piece::None;
  }
}

constexpr std::uint8_t castle_bit(char c) {
  switch (c) {
    case 'K': return 1;
    case 'Q': return 2;
    case 'k': return 4;
    case 'q': return 8;
    default: return 0;
  }
}

constexpr char file_char(File file) {
  return static_cast<char>('a' + file_index(file));
}

constexpr char rank_char(Rank rank) {
  return static_cast<char>('1' + rank_index(rank));
}

constexpr File char_to_file(char c) {
  return (c >= 'a' && c <= 'h') ? static_cast<File>(c - 'a') : File::None;
}

constexpr Rank char_to_rank(char c) {
  return (c >= '1' && c <= '8') ? static_cast<Rank>(c - '1') : Rank::None;
}

bool parse_int(std::string_view text, int& out) {
  if (text.empty()) {
    return false;
  }
  int value = 0;
  for (char c : text) {
    if (c < '0' || c > '9') {
      return false;
    }
    value = value * 10 + (c - '0');
    if (value > 100000) {
      return false;  // Not a plausible move counter, and would overflow.
    }
  }
  out = value;
  return true;
}

}  // namespace

Position::Position() {
  // A function-local static is initialised exactly once, even if several threads
  // create their first Position at the same time.
  [[maybe_unused]] static const bool tables_ready = [] {
    zobrist::init_zobrist();
    attacks::init_attacks();
    magic::init_magic();
    return true;
  }();
  set_startpos();
}

void Position::clear() {
  by_piece_.fill(0);
  occ_.fill(0);
  occ_all_ = 0;
  piece_on_.fill(Piece::None);
  king_sq_ = {Square::None, Square::None};
  side_to_move_ = Color::White;
  castling_rights_ = 0;
  ep_square_ = Square::None;
  halfmove_clock_ = 0;
  fullmove_number_ = 1;
  plies_since_null_ = 0;
  key_ = 0;
  nnue::reset(nnue_state_);
}

void Position::set_startpos() {
  setFromFEN("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

bool Position::setFromFEN(std::string_view fen) {
  if (fen == "startpos") {
    set_startpos();
    return true;
  }

  // Parse into a copy so a bad FEN cannot leave this position half-built.
  Position parsed = *this;
  if (!parsed.parseFEN(fen)) {
    return false;
  }
  *this = std::move(parsed);
  return true;
}

bool Position::parseFEN(std::string_view fen) {
  clear();

  std::string_view fields[6]{};
  std::size_t count = 0;
  std::size_t start = 0;
  while (start < fen.size() && count < 6) {
    std::size_t end = fen.find(' ', start);
    if (end == std::string_view::npos) {
      end = fen.size();
    }
    fields[count++] = fen.substr(start, end - start);
    start = end + 1;
    while (start < fen.size() && fen[start] == ' ') {
      ++start;
    }
  }

  if (count < 4) {
    return false;
  }

  int rank = 7;
  int file = 0;
  for (char c : fields[0]) {
    if (c == '/') {
      if (file != 8 || rank == 0) {
        return false;
      }
      --rank;
      file = 0;
      continue;
    }

    if (c >= '1' && c <= '8') {
      file += c - '0';
      if (file > 8) {
        return false;
      }
      continue;
    }

    if (file >= 8) {
      return false;
    }

    const Piece piece = piece_from_char(c);
    if (piece == Piece::None) {
      return false;
    }

    const Square square = static_cast<Square>((rank << 3) + file);
    put_piece(square, piece);
    ++file;
  }

  if (rank != 0 || file != 8) {
    return false;
  }

  if (fields[1] == "w") {
    side_to_move_ = Color::White;
  } else if (fields[1] == "b") {
    side_to_move_ = Color::Black;
  } else {
    return false;
  }

  if (fields[2] != "-") {
    for (char c : fields[2]) {
      const std::uint8_t bit = castle_bit(c);
      if (bit == 0) {
        return false;
      }
      castling_rights_ |= bit;
    }
  }

  if (fields[3] != "-") {
    if (fields[3].size() != 2) {
      return false;
    }
    ep_square_ = square_from_chars(fields[3][0], fields[3][1]);
    if (ep_square_ == Square::None) {
      return false;
    }
  }

  if (count >= 5) {
    if (!parse_int(fields[4], halfmove_clock_)) {
      return false;
    }
  }

  if (count >= 6) {
    if (!parse_int(fields[5], fullmove_number_)) {
      return false;
    }
  }

  // The move generator relies on these holding.
  for (const Color color : {Color::White, Color::Black}) {
    if (popcount(pieces(color, PieceType::King)) != 1 || popcount(occ(color)) > 16) {
      return false;
    }
    if (pieces(color, PieceType::Pawn) & (Rank1Mask | Rank8Mask)) {
      return false;
    }
  }
  if (inCheck(opposite(side_to_move_))) {
    return false;
  }

  // Drop castling rights whose king or rook is not at home.
  const auto keep_right = [this](std::uint8_t right, Square king, Square rook, Color color) {
    if (piece_on(king) != make_piece(color, PieceType::King) ||
        piece_on(rook) != make_piece(color, PieceType::Rook)) {
      castling_rights_ &= static_cast<std::uint8_t>(~right);
    }
  };
  keep_right(1, Square::E1, Square::H1, Color::White);
  keep_right(2, Square::E1, Square::A1, Color::White);
  keep_right(4, Square::E8, Square::H8, Color::Black);
  keep_right(8, Square::E8, Square::A8, Color::Black);

  // Drop the en passant square unless a pawn could have just passed it and can be taken.
  if (ep_square_ != Square::None) {
    const bool white_to_move = side_to_move_ == Color::White;
    const int forward = white_to_move ? 8 : -8;
    const bool right_rank =
        rank_of(ep_square_) == (white_to_move ? Rank::Rank6 : Rank::Rank3);
    const int ep = square_index(ep_square_);
    if (!right_rank || piece_on(ep_square_) != Piece::None ||
        piece_on(static_cast<Square>(ep + forward)) != Piece::None ||
        piece_on(static_cast<Square>(ep - forward)) !=
            make_piece(opposite(side_to_move_), PieceType::Pawn) ||
        !canTakeEnPassant(side_to_move_, ep_square_)) {
      ep_square_ = Square::None;
    }
  }

  key_ = compute_key();
  return true;
}

bool Position::canTakeEnPassant(Color us, Square to) const {
  const Color them = opposite(us);
  const Bitboard captured = square_bb(ep_captured_square(us, to));
  const Bitboard king = pieces(us, PieceType::King);
  // The squares a pawn of ours can take from are those a pawn of theirs on `to` attacks.
  Bitboard takers = attacks::PawnAtt[static_cast<int>(them)][square_index(to)] &
                    pieces(us, PieceType::Pawn);
  for (; takers; takers &= takers - 1) {
    const Bitboard taker = takers & (~takers + 1);
    // Two pawns leave a line at once, so test the resulting board.
    const Bitboard occ = (occ_all() & ~taker & ~captured) | square_bb(to);
    if (!king || !(attackersTo(static_cast<Square>(lsb_index(king)), them, occ) & ~captured)) return true;
  }
  return false;
}

std::string Position::toFEN() const {
  std::string out;
  out.reserve(64);

  for (int rank = 7; rank >= 0; --rank) {
    int empty = 0;
    for (int file = 0; file < 8; ++file) {
      const Square square = static_cast<Square>((rank << 3) + file);
      const Piece piece = piece_on_[square_index(square)];
      if (piece == Piece::None) {
        ++empty;
      } else {
        if (empty > 0) {
          out.push_back(static_cast<char>('0' + empty));
          empty = 0;
        }
        out.push_back(piece_to_char(piece));
      }
    }
    if (empty > 0) {
      out.push_back(static_cast<char>('0' + empty));
    }
    if (rank > 0) {
      out.push_back('/');
    }
  }

  out.push_back(' ');
  out.push_back(side_to_move_ == Color::White ? 'w' : 'b');
  out.push_back(' ');

  if (castling_rights_ == 0) {
    out.push_back('-');
  } else {
    if (castling_rights_ & 1) out.push_back('K');
    if (castling_rights_ & 2) out.push_back('Q');
    if (castling_rights_ & 4) out.push_back('k');
    if (castling_rights_ & 8) out.push_back('q');
  }

  out.push_back(' ');
  if (ep_square_ == Square::None) {
    out.push_back('-');
  } else {
    out.push_back(file_char(file_of(ep_square_)));
    out.push_back(rank_char(rank_of(ep_square_)));
  }

  out.push_back(' ');
  out += std::to_string(halfmove_clock_);
  out.push_back(' ');
  out += std::to_string(fullmove_number_);

  return out;
}

ZobristKey Position::compute_key() const {
  ZobristKey key = 0;

  for (int color = 0; color < 2; ++color) {
    for (int type = 0; type < 6; ++type) {
      Bitboard bb = by_piece_[color * 6 + type];
      while (bb) {
        const int sq = pop_lsb(bb);
        key ^= zobrist::piece[color][type][sq];
      }
    }
  }

  key ^= zobrist::castling[castling_rights_ & 0xF];

  if (side_to_move_ == Color::Black) {
    key ^= zobrist::side;
  }

  if (ep_square_ != Square::None) {
    const int file = file_index(file_of(ep_square_));
    if (file >= 0 && file < 8) {
      key ^= zobrist::ep_file[file];
    }
  }

  return key;
}

bool Position::verify() const {
  Bitboard occ_white = 0;
  Bitboard occ_black = 0;

  for (int type = 0; type < 6; ++type) {
    occ_white |= by_piece_[type];
    occ_black |= by_piece_[6 + type];
  }

  if (occ_white != occ_[0] || occ_black != occ_[1]) {
    return false;
  }

  if ((occ_white | occ_black) != occ_all_) {
    return false;
  }

  for (int sq = 0; sq < 64; ++sq) {
    const Bitboard mask = 1ULL << sq;
    const Piece piece = piece_on_[sq];
    if (piece == Piece::None) {
      if ((occ_all_ & mask) != 0) {
        return false;
      }
    } else {
      const Color color = color_of(piece);
      const PieceType type = piece_type_of(piece);
      if (color == Color::None || type == PieceType::None) {
        return false;
      }
      if ((by_piece_[static_cast<int>(piece)] & mask) == 0) {
        return false;
      }
    }
  }

  for (int color = 0; color < 2; ++color) {
    if (by_piece_[color * 6 + static_cast<int>(PieceType::King)] != square_bb(king_sq_[color])) {
      return false;
    }
  }

  if (compute_key() != key_) {
    return false;
  }

  return true;
}

bool Position::isSquareAttacked(Square square, Color byColor, Bitboard occ) const {
  const int sq = square_index(square);
  const Bitboard* by = by_piece_.data() + static_cast<int>(byColor) * 6;
  const Bitboard queens = by[static_cast<int>(PieceType::Queen)];
  return (attacks::KnightAtt[sq] & by[static_cast<int>(PieceType::Knight)]) ||
         (attacks::PawnAtt[static_cast<int>(opposite(byColor))][sq] &
          by[static_cast<int>(PieceType::Pawn)]) ||
         (attacks::KingAtt[sq] & by[static_cast<int>(PieceType::King)]) ||
         (magic::bishopAttacks(sq, occ) & (by[static_cast<int>(PieceType::Bishop)] | queens)) ||
         (magic::rookAttacks(sq, occ) & (by[static_cast<int>(PieceType::Rook)] | queens));
}

Bitboard Position::attackersTo(Square square, Color byColor, Bitboard occ) const {
  const int sq = square_index(square);
  const Bitboard* by = by_piece_.data() + static_cast<int>(byColor) * 6;
  const Bitboard queens = by[static_cast<int>(PieceType::Queen)];
  return (attacks::KnightAtt[sq] & by[static_cast<int>(PieceType::Knight)]) |
         (attacks::PawnAtt[static_cast<int>(opposite(byColor))][sq] &
          by[static_cast<int>(PieceType::Pawn)]) |
         (attacks::KingAtt[sq] & by[static_cast<int>(PieceType::King)]) |
         (magic::bishopAttacks(sq, occ) & (by[static_cast<int>(PieceType::Bishop)] | queens)) |
         (magic::rookAttacks(sq, occ) & (by[static_cast<int>(PieceType::Rook)] | queens));
}

bool Position::hasInsufficientMaterial() const {
  const auto both = [this](PieceType type) {
    return pieces(Color::White, type) | pieces(Color::Black, type);
  };
  if (both(PieceType::Pawn) | both(PieceType::Rook) | both(PieceType::Queen)) {
    return false;
  }
  const Bitboard knights = both(PieceType::Knight);
  const Bitboard bishops = both(PieceType::Bishop);
  if (popcount(knights | bishops) <= 1) {
    return true;
  }
  constexpr Bitboard kLightSquares = 0x55AA55AA55AA55AAULL;
  return !knights && (!(bishops & kLightSquares) || !(bishops & ~kLightSquares));
}

bool Position::hasNonPawnMaterial(Color color) const {
  return (occ(color) & ~pieces(color, PieceType::Pawn) & ~pieces(color, PieceType::King)) != 0;
}

bool Position::inCheck(Color color) const {
  if (color == Color::None) {
    return false;
  }

  const Square king_sq = king_sq_[static_cast<int>(color)];
  if (king_sq == Square::None) {
    return false;
  }

  return isSquareAttacked(king_sq, opposite(color));
}

void Position::apply_move(Move move) {
  Undo undo{};
  doMove(*this, move, undo);
  // Nothing will be undone past this point, so drop the old accumulators.
  nnue::reset(nnue_state_);
}

}  // namespace aurora
