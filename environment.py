"""Five-by-five Gridworld. Actions are ordered up, right, down, left.

The module has two layers:
  * transition(): a pure, deterministic one-step model. Value Iteration plans
    with it directly, and the simulator below calls it for every move, so the
    planner and the learners always see exactly the same rules.
  * Gridworld: the episodic simulator with the reset()/step() interface used
    for training and evaluation. Its keyword arguments switch on the held-out
    variants used only in the bonus experiment (robustness.py).
"""
from functools import cache
from random import Random

# Map legend: S start, C coin, G goal, # wall, . floor. Row 0 is the top row.
MAP = ("S...C", ".##..", "...#.", ".#...", "....G")
# Index = action id: 0 up, 1 right, 2 down, 3 left, as (row change, column change).
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
LIMIT = 50                # Episode is truncated (counted as a failure) after 50 moves.
START = (0, 0, False)     # State = (row, column, coin already collected?).
# Every state an agent can be in before the episode ends. Walls are never
# occupied, the goal is terminal, and standing on the coin cell implies the
# coin has been collected, so (coin cell, False) cannot occur.
STATES = [(r, c, coin) for r, row in enumerate(MAP) for c, tile in enumerate(row)
          for coin in (False, True) if tile not in "#G" and (tile != "C" or coin)]
# Bonus variant (i): the 18 ordinary floor cells, without the coin, as start states.
NEW_STARTS = [(r, c, False) for r, row in enumerate(MAP)
              for c, tile in enumerate(row) if tile == "."]


@cache
def transition(state, action, coin_bonus=5):
    """Pure one-step model shared by planning and simulation.

    Returns (next_state, reward, reached_goal). Reward = -1 per attempted move,
    + coin_bonus the first time the coin cell is entered, + 20 on entering G.
    """
    r, c, coin = state
    dr, dc = MOVES[action]
    nr, nc = r + dr, c + dc
    # Moving off the board or into a wall leaves the agent where it was
    # (the move is still charged -1).
    if not (0 <= nr < 5 and 0 <= nc < 5) or MAP[nr][nc] == "#":
        nr, nc = r, c
    tile = MAP[nr][nc]
    pickup = tile == "C" and not coin   # The coin pays out only once per episode.
    goal = tile == "G"
    return (nr, nc, coin or pickup), -1 + coin_bonus * pickup + 20 * goal, goal


class Gridworld:
    """Episodic simulator: reset() -> state, step(action) -> (state, reward, goal, timeout).

    Default arguments give the original training game. The bonus experiment
    changes exactly one of them per held-out variant:
      random_start=True     start uniformly on NEW_STARTS instead of S
      slip_probability=p    with probability p the move is rotated 90 degrees
      coin_bonus=k          the first coin pickup pays k instead of 5
    """

    def __init__(self, *, random_start=False, slip_probability=0.0, coin_bonus=5, rng=None):
        self.random_start = random_start
        self.slip_probability = slip_probability
        self.coin_bonus = coin_bonus
        # A seeded Random makes start draws and slips reproducible.
        self.rng = rng if rng is not None else Random()
        self.finished = True

    def reset(self):
        """Start a new episode and return the initial state."""
        self.state = self.rng.choice(NEW_STARTS) if self.random_start else START
        self.steps, self.finished = 0, False
        return self.state

    def step(self, action):
        """Apply one action. `goal` and `timeout` are the two termination signals."""
        if self.finished:
            raise RuntimeError("Call reset before another step.")
        if action not in range(len(MOVES)):
            raise ValueError("Action must be 0, 1, 2 or 3.")
        # A slip rotates the intended action left or right with equal chance.
        if self.slip_probability and self.rng.random() < self.slip_probability:
            action = (action + self.rng.choice((-1, 1))) % len(MOVES)
        self.state, reward, goal = transition(self.state, action, self.coin_bonus)
        self.steps += 1
        # Truncation: the 50th move without reaching G ends the episode as a failure.
        timeout = self.steps >= LIMIT and not goal
        self.finished = goal or timeout
        return self.state, reward, goal, timeout
