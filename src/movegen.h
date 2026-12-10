#pragma once

#include "move.h"
#include "position.h"

namespace aurora {

// Pseudo-legal generators: the moves may leave the mover's own king in check.
void generateCaptures(const Position& position, MoveList& moves);
void generateQuiets(const Position& position, MoveList& moves);
void generateMoves(const Position& position, MoveList& moves);

// All strictly legal moves.
void generateLegalMoves(const Position& position, MoveList& moves);

// Legal captures (including en passant) plus promotions to a queen, for use in
// quiescence search. Underpromotions are left out.
void generateLegalTacticalMoves(const Position& position, MoveList& moves);

// Whether a legal move checks the opponent, worked out without playing it.
bool givesCheck(const Position& position, Move move);

}  // namespace aurora
