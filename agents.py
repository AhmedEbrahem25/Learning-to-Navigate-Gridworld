"""Tabular algorithms implemented using the Python standard library."""
from math import exp
from random import Random
from environment import Gridworld, STATES, transition

GAMMA = 0.95
EPISODES = 1500
ACTIONS = range(4)


def greedy(row):
    return max(ACTIONS, key=row.__getitem__)


def value_iteration(seed=None):
    # Independent initial estimates for the five fits. Bellman backups stay exact.
    rng = Random(seed)
    values = {s: 0.0 if seed is None else rng.uniform(-0.01, 0.01) for s in STATES}
    residuals = []
    def backup(s, a):
        nxt, r, goal = transition(s, a)
        return r if goal else r + GAMMA * values[nxt]

    while True:
        scores = {s: [backup(s, a) for a in ACTIONS] for s in STATES}
        updated = {s: max(row) for s, row in scores.items()}
        delta = max(abs(updated[s] - values[s]) for s in STATES)
        residuals.append(delta)
        values = updated
        if delta < 1e-8:
            return scores, residuals


def q_learning(seed):
    rng, env = Random(seed), Gridworld()
    q = {s: [0.0] * 4 for s in STATES}
    history = []
    for ep in range(EPISODES):
        s, total = env.reset(), 0
        epsilon = max(0.05, 1 - ep / 1000)
        while not env.finished:
            a = rng.randrange(4) if rng.random() < epsilon else greedy(q[s])
            nxt, r, goal, _ = env.step(a)
            # A timeout cuts sampling short; only the goal has zero future value.
            target = r if goal else r + GAMMA * max(q[nxt])
            q[s][a] += 0.2 * (target - q[s][a])
            s, total = nxt, total + r
        history.append(total)
    return q, history


def softmax(row):
    offset = max(row)
    weights = [exp(x - offset) for x in row]
    total = sum(weights)
    return [w / total for w in weights]


def reinforce(seed):
    rng, env = Random(seed), Gridworld()
    prefs = {s: [0.0] * 4 for s in STATES}
    baseline = dict.fromkeys(STATES, 0.0)
    history = []
    for _ in range(EPISODES):
        s, trajectory = env.reset(), []
        while not env.finished:
            probs = softmax(prefs[s])
            a = rng.choices(ACTIONS, weights=probs)[0]
            nxt, r, _, _ = env.step(a)
            trajectory.append((s, a, probs, r))
            s = nxt
        # Use probabilities and state baselines from before this episode's updates.
        old_baseline = baseline.copy()
        future = 0.0
        for t in reversed(range(len(trajectory))):
            s, a, probs, r = trajectory[t]
            future = r + GAMMA * future
            scale = 0.012 * GAMMA ** t * (future - old_baseline[s])
            for b in ACTIONS:
                prefs[s][b] += scale * ((a == b) - probs[b])
            baseline[s] += 0.05 * (future - baseline[s])
        history.append(sum(step[3] for step in trajectory))
    return prefs, history
