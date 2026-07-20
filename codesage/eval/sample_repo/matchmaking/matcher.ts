import { Player } from "./player";

/** Maximum skill-rating gap allowed between two matched players. */
const MAX_RATING_GAP = 150;

/** A pair of players proposed as an opponent match. */
export interface Match {
  playerA: Player;
  playerB: Player;
  ratingGap: number;
}

/**
 * Finds the closest opponent for `player` within MAX_RATING_GAP, or null
 * if nobody in `pool` qualifies.
 */
export function findOpponent(player: Player, pool: Player[]): Player | null {
  let best: Player | null = null;
  let bestGap = Infinity;
  for (const candidate of pool) {
    const gap = Math.abs(candidate.rating - player.rating);
    if (gap <= MAX_RATING_GAP && gap < bestGap) {
      best = candidate;
      bestGap = gap;
    }
  }
  return best;
}

// Builds a Match record once an opponent has been found via findOpponent.
const buildMatch = (playerA: Player, playerB: Player): Match => {
  return {
    playerA,
    playerB,
    ratingGap: Math.abs(playerA.rating - playerB.rating),
  };
};

/** Runs matchmaking for an entire queue, pairing players greedily by rating. */
export class Matchmaker {
  private queue: Player[] = [];

  /** Adds a player to the matchmaking queue. */
  enqueue(player: Player): void {
    this.queue.push(player);
  }

  /** Pairs up as many players as possible and returns the resulting matches. */
  runRound(): Match[] {
    const matches: Match[] = [];
    while (this.queue.length > 1) {
      const player = this.queue.shift()!;
      const opponent = findOpponent(player, this.queue);
      if (!opponent) continue;
      this.queue = this.queue.filter((p) => p !== opponent);
      matches.push(buildMatch(player, opponent));
    }
    return matches;
  }
}
