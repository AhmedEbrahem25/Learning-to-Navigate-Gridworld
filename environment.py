"""Five-by-five Gridworld. Actions are ordered up, right, down, left."""
from functools import cache
from random import Random

MAP = ("S...C", ".##..", "...#.", ".#...", "....G")
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
LIMIT = 50
START = (0, 0, False)
STATES = [(r, c, coin) for r, row in enumerate(MAP) for c, tile in enumerate(row)
          for coin in (False, True) if tile not in "#G" and (tile != "C" or coin)]
NEW_STARTS = [(r, c, False) for r, row in enumerate(MAP)
              for c, tile in enumerate(row) if tile == "."]


@cache
def transition(state, action, coin_bonus=5):
    """Pure one-step model shared by planning and simulation."""
    r, c, coin = state
    dr, dc = MOVES[action]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < 5 and 0 <= nc < 5) or MAP[nr][nc] == "#":
        nr, nc = r, c
    tile = MAP[nr][nc]
    pickup = tile == "C" and not coin
    goal = tile == "G"
    return (nr, nc, coin or pickup), -1 + coin_bonus * pickup + 20 * goal, goal


class Gridworld:
    def __init__(self, *, random_start=False, slip_probability=0.0, coin_bonus=5, rng=None):
        self.random_start = random_start
        self.slip_probability = slip_probability
        self.coin_bonus = coin_bonus
        self.rng = rng if rng is not None else Random()
        self.finished = True

    def reset(self):
        self.state = self.rng.choice(NEW_STARTS) if self.random_start else START
        self.steps, self.finished = 0, False
        return self.state

    def step(self, action):
        if self.finished:
            raise RuntimeError("Call reset before another step.")
        if action not in range(len(MOVES)):
            raise ValueError("Action must be 0, 1, 2 or 3.")
        # A slip rotates the intended action left or right with equal chance.
        if self.slip_probability and self.rng.random() < self.slip_probability:
            action = (action + self.rng.choice((-1, 1))) % len(MOVES)
        self.state, reward, goal = transition(self.state, action, self.coin_bonus)
        self.steps += 1
        timeout = self.steps >= LIMIT and not goal
        self.finished = goal or timeout
        return self.state, reward, goal, timeout
