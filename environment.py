"""Five-by-five Gridworld. Actions are ordered up, right, down, left."""
from functools import cache

MAP = ("S...C", ".##..", "...#.", ".#...", "....G")
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
LIMIT = 50
START = (0, 0, False)
STATES = [(r, c, coin) for r, row in enumerate(MAP) for c, tile in enumerate(row)
          for coin in (False, True) if tile not in "#G" and (tile != "C" or coin)]


@cache
def transition(state, action):
    """Pure one-step model shared by planning and simulation."""
    r, c, coin = state
    dr, dc = MOVES[action]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < 5 and 0 <= nc < 5) or MAP[nr][nc] == "#":
        nr, nc = r, c
    tile = MAP[nr][nc]
    pickup = tile == "C" and not coin
    goal = tile == "G"
    return (nr, nc, coin or pickup), -1 + 5 * pickup + 20 * goal, goal


class Gridworld:
    def reset(self):
        self.state, self.steps, self.finished = START, 0, False
        return self.state

    def step(self, action):
        if self.finished:
            raise RuntimeError("Call reset before another step.")
        if action not in range(len(MOVES)):
            raise ValueError("Action must be 0, 1, 2 or 3.")
        self.state, reward, goal = transition(self.state, action)
        self.steps += 1
        timeout = self.steps >= LIMIT and not goal
        self.finished = goal or timeout
        return self.state, reward, goal, timeout
