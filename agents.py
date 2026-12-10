"""Tabular algorithms implemented using the Python standard library.

Every method returns (table, history):
  table   state -> list of 4 action scores (backups, Q-values or preferences);
          the deployed policy is always the greedy argmax of a row.
  history Value Iteration: largest value change per sweep;
          the learners: undiscounted training reward per episode.
"""
from math import exp
from random import Random
from environment import Gridworld, STATES, transition

# Shared settings, identical for all three methods.
GAMMA = 0.95       # Discount factor.
EPISODES = 1500    # Training budget for each sampled learner and seed.
ACTIONS = range(4)


def greedy(row):
    """Index of the largest score; ties go to the lowest index (up, right, down, left)."""
    return max(ACTIONS, key=row.__getitem__)


# ---------------------------------------------------------------------------
# Dynamic Programming: Value Iteration (needs the full transition model)
# ---------------------------------------------------------------------------
def value_iteration(seed=None):
    # Independent initial estimates for the five fits. Bellman backups stay exact.
    rng = Random(seed)
    values = {s: 0.0 if seed is None else rng.uniform(-0.01, 0.01) for s in STATES}
    residuals = []

    def backup(s, a):
        # One-step lookahead r + gamma * V(s'). The goal is terminal, so its
        # future value is zero.
        nxt, r, goal = transition(s, a)
        return r if goal else r + GAMMA * values[nxt]

    while True:
        # Synchronous sweep: every state is updated from the previous sweep's values.
        scores = {s: [backup(s, a) for a in ACTIONS] for s in STATES}
        updated = {s: max(row) for s, row in scores.items()}   # Bellman optimality.
        delta = max(abs(updated[s] - values[s]) for s in STATES)
        residuals.append(delta)
        values = updated
        if delta < 1e-8:            # Converged: values no longer change.
            return scores, residuals


# ---------------------------------------------------------------------------
# Temporal-Difference control: Q-learning (model-free, off-policy)
# ---------------------------------------------------------------------------
def q_learning(seed, alpha=0.2):
    """alpha is exposed only for the sensitivity check; the experiment uses 0.2."""
    rng, env = Random(seed), Gridworld()
    q = {s: [0.0] * 4 for s in STATES}
    history = []
    for ep in range(EPISODES):
        s, total = env.reset(), 0
        # Exploration decays linearly from 1.0 to 0.05 over the first 1,000 episodes.
        epsilon = max(0.05, 1 - ep / 1000)
        while not env.finished:
            # Epsilon-greedy behaviour policy.
            a = rng.randrange(4) if rng.random() < epsilon else greedy(q[s])
            nxt, r, goal, _ = env.step(a)
            # TD target uses the greedy value of the next state (off-policy).
            # A timeout cuts sampling short; only the goal has zero future value.
            target = r if goal else r + GAMMA * max(q[nxt])
            q[s][a] += alpha * (target - q[s][a])        # Step size alpha (default 0.2).
            s, total = nxt, total + r
        history.append(total)
    return q, history


# ---------------------------------------------------------------------------
# Policy gradient: REINFORCE with a per-state baseline (softmax tabular policy)
# ---------------------------------------------------------------------------
def softmax(row):
    """Numerically stable softmax over the four action preferences."""
    offset = max(row)
    weights = [exp(x - offset) for x in row]
    total = sum(weights)
    return [w / total for w in weights]


def reinforce(seed, lr=0.012):
    """lr is exposed only for the sensitivity check; the experiment uses 0.012."""
    rng, env = Random(seed), Gridworld()
    prefs = {s: [0.0] * 4 for s in STATES}           # Policy parameters theta(s, a).
    baseline = dict.fromkeys(STATES, 0.0)            # Running estimate of return from s.
    history = []
    for _ in range(EPISODES):
        # 1. Sample a full episode with the current stochastic policy.
        s, trajectory = env.reset(), []
        while not env.finished:
            probs = softmax(prefs[s])
            a = rng.choices(ACTIONS, weights=probs)[0]
            nxt, r, _, _ = env.step(a)
            trajectory.append((s, a, probs, r))
            s = nxt
        # 2. Monte Carlo update, walking backwards to accumulate the return G_t.
        # Use probabilities and state baselines from before this episode's updates.
        old_baseline = baseline.copy()
        future = 0.0
        for t in reversed(range(len(trajectory))):
            s, a, probs, r = trajectory[t]
            future = r + GAMMA * future                              # G_t
            # Learning rate (default 0.012) times gamma^t times the advantage G_t - B(s_t).
            scale = lr * GAMMA ** t * (future - old_baseline[s])
            # Gradient of log softmax: 1(a == b) - pi(b | s).
            for b in ACTIONS:
                prefs[s][b] += scale * ((a == b) - probs[b])
            baseline[s] += 0.05 * (future - baseline[s])             # Baseline step 0.05.
        history.append(sum(step[3] for step in trajectory))
    return prefs, history
