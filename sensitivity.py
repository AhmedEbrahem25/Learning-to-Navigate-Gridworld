"""Post-hoc step-size sensitivity on the original game.

The main experiment fixed alpha = 0.2 (Q-learning) and lr = 0.012 (REINFORCE)
before this check was run. This script only documents how those choices
affect performance; its results were not used to pick the reported settings,
and it never touches the held-out bonus variants.

For each setting: five training seeds (0-4), 1,500 episodes each, then the
frozen greedy policy is played once from S (the original game is deterministic,
so one rollout equals any number of evaluation episodes).
"""
from statistics import mean, stdev

from agents import greedy, q_learning, reinforce
from environment import Gridworld
from robustness import SEEDS, play, save_csv

SETTINGS = [
    ("Q-learning", "alpha", (0.05, 0.2, 0.5), lambda seed, v: q_learning(seed, alpha=v)),
    ("REINFORCE", "lr", (0.003, 0.012, 0.048), lambda seed, v: reinforce(seed, lr=v)),
]


def main():
    rows = []
    for method, name, values, train in SETTINGS:
        for value in values:
            returns, successes, late = [], [], []
            for seed in SEEDS:
                table, history = train(seed, value)
                policy = {s: greedy(row) for s, row in table.items()}
                score, goal, _ = play(policy, Gridworld())
                returns.append(score)
                successes.append(100 * goal)
                late.append(mean(history[-100:]))   # Training reward, last 100 episodes.
            rows.append((method, name, value, len(returns), mean(returns), stdev(returns),
                         mean(successes), sum(r == 17 for r in returns), mean(late)))
            print(*rows[-1])
    save_csv("sensitivity.csv", ["method", "parameter", "value", "seeds", "return_mean",
                                 "return_sd", "success_pct", "coin_route_runs",
                                 "last100_train_reward"], rows)


if __name__ == "__main__":
    main()
