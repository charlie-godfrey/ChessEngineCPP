#include "movegen.h"
#include "position.h"
#include "check.h"


int main() {
  aurora::Position position;
  aurora::MoveList moves;
  aurora::generateMoves(position, moves);
  CHECK(moves.size() == 20);
  return 0;
}
