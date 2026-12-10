"""Replay the saved policies on the original map and three held-out variants.

No training happens here: every policy is loaded from results/ and only
queried. Each variant changes exactly one factor of the original game.
"""
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from environment import Gridworld

RESULTS = Path(__file__).resolve().parent / "results"
METHODS = ("Value Iteration", "Q-learning", "REINFORCE")
SEEDS = range(5)
EVAL_EPISODES = 100
# Variant configurations. They are never used for training or tuning.
CONDITIONS = {
    "Original": {},
    "New starts": {"random_start": True},          # (i) start-state distribution
    "Slippery moves": {"slip_probability": 0.20},  # (ii) transition dynamics
    "Smaller coin": {"coin_bonus": 1},             # (iii) reward schedule
}


def policy_file(method, seed):
    """Seed-0 policies sit in results/ (used by the demo); seeds 1-4 in results/policies/."""
    if seed == 0:
        return RESULTS / (method + ".json")
    return RESULTS / "policies" / f"{method}-{seed}.json"


def read_policy(method, seed):
    rows = json.loads(policy_file(method, seed).read_text())
    return {(r, c, coin): action for r, c, coin, action in rows}


def evaluation_seed(seed, episode):
    """The table and demo use one-based episode numbers."""
    return 10000 + seed * EVAL_EPISODES + episode - 1


def play(policy, env):
    """Run one episode with a frozen state->action policy. Nothing is updated."""
    state = env.reset()
    path, total = [state], 0
    while not env.finished:
        state, reward, goal, _ = env.step(policy[state])
        total += reward
        path.append(state)
    return total, goal, path


def save_csv(name, headings, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(headings)
        writer.writerows(rows)


def plot_results(summary):
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True, layout="constrained")
    colors = ("#247B75", "#375F97", "#98613E")
    for method_index, (method, color) in enumerate(zip(METHODS, colors)):
        rows = [row for row in summary if row[0] == method]
        x = [i + (method_index - 1) * 0.20 for i in range(len(rows))]
        for ax, column in zip(axes, (2, 4)):
            ax.errorbar(x, [r[column] for r in rows], yerr=[r[column+1] for r in rows],
                        fmt="o", capsize=4, color=color, label=method)
    axes[0].set_ylabel("Mean episode return")
    axes[1].set_ylabel("Goal reached (%)")
    axes[1].set_xticks(range(len(CONDITIONS)), list(CONDITIONS))
    axes[1].set_ylim(-2, 106)
    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(loc="lower left", ncol=3, fontsize=9)
    fig.savefig(RESULTS / "robustness.png", dpi=170)
    plt.close(fig)


def main():
    episodes, runs, summary = [], [], []
    for method in METHODS:
        by_condition = {name: [] for name in CONDITIONS}
        for seed in SEEDS:
            policy = read_policy(method, seed)
            for condition, settings in CONDITIONS.items():
                scores, successes = [], []
                for episode in range(1, EVAL_EPISODES + 1):
                    # Common test randomness across methods within each seed.
                    test_seed = evaluation_seed(seed, episode)
                    env = Gridworld(**settings, rng=Random(test_seed))
                    score, goal, path = play(policy, env)
                    scores.append(score)
                    successes.append(goal)
                    episodes.append((method, seed, condition, episode, test_seed,
                                     *path[0][:2], *path[-1][:2], int(path[-1][2]),
                                     len(path)-1, score, int(goal)))
                metrics = mean(scores), 100 * mean(successes)
                by_condition[condition].append(metrics)
                runs.append((method, seed, condition, *metrics))
        # Paired change from the same seed's original-game result, averaged over seeds.
        baseline = by_condition["Original"]
        for condition, metrics in by_condition.items():
            rewards, rates = zip(*metrics)
            reward_change = mean(row[0]-base[0] for row, base in zip(metrics, baseline))
            rate_change = mean(row[1]-base[1] for row, base in zip(metrics, baseline))
            summary.append((method, condition, mean(rewards), stdev(rewards),
                            mean(rates), stdev(rates), reward_change, rate_change))
    save_csv("robustness_episodes.csv",
             ["method","seed","condition","episode","test_seed","start_row","start_col",
              "end_row","end_col","coin","steps","reward","success"], episodes)
    save_csv("robustness_runs.csv", ["method","seed","condition","reward","success_pct"], runs)
    save_csv("robustness_summary.csv", ["method","condition","reward_mean","reward_sd",
             "success_pct","success_sd_pp","delta_reward","delta_success_pp"], summary)
    plot_results(summary)


if __name__ == "__main__":
    main()
