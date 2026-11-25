"""Run the fixed experiment and regenerate the tables, figures and demo policies."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from agents import greedy, q_learning, reinforce, value_iteration
from environment import Gridworld, transition

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = range(5)


def rollout(table):
    env = Gridworld()
    s = env.reset()
    path, total = [s], 0
    while not env.finished:
        s, r, goal, _ = env.step(greedy(table[s]))
        total += r
        path.append(s)
    return total, goal, path


def save_csv(name, headings, rows):
    with (RESULTS / name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headings)
        writer.writerows(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    runs, episodes, training, summaries = [], [], [], []
    fig, (curve, residual) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method, trainer in [("Value Iteration", None), ("Q-learning", q_learning),
                            ("REINFORCE", reinforce)]:
        per_seed, curves = [], []
        for seed in (SEEDS if trainer else [0]):
            transition.cache_clear()
            start = perf_counter()
            table, history = trainer(seed) if trainer else value_iteration()
            elapsed = perf_counter() - start
            scores, successes = [], []
            # Freeze the final policy. Evaluation never updates a parameter.
            for i in range(100):
                score, success, path = rollout(table)
                episodes.append((method, seed, i + 1, score, int(success), len(path)-1))
                scores.append(score)
                successes.append(success)
            if seed == 0:
                policy = [[*s, greedy(row)] for s, row in table.items()]
                (RESULTS / (method + ".json")).write_text(json.dumps(policy))
            row = (mean(scores), 100 * mean(successes), elapsed)
            per_seed.append(row)
            runs.append((method, seed, *row, len(history)))
            training.extend((method, seed, i+1, v) for i, v in enumerate(history))
            if trainer:
                curves.append([mean(history[i:i+50]) for i in range(0, len(history), 50)])
            else:
                residual.plot(range(1,len(history)+1), history, marker="o", color="#5745A1")
        columns = list(zip(*per_seed))
        summaries.append([method, len(per_seed), *[
            val for col in columns for val in (mean(col), stdev(col) if len(col)>1 else "")
        ]])
        if curves:
            curve.plot([50*(i+1) for i in range(len(curves[0]))],
                       [mean(block) for block in zip(*curves)], label=method)
    curve.set(xlabel="Training episode", ylabel="Mean episode reward",
              title="A. Experience-based learning")
    curve.legend()
    residual.set(xlabel="Planning sweep", ylabel="Maximum value change",
                 title="B. Value Iteration")
    fig.savefig(RESULTS / "convergence.png", dpi=150)
    plt.close(fig)
    save_csv("training.csv", ["method","seed","episode_or_sweep","reward_or_residual"], training)
    save_csv("evaluation.csv", ["method","seed","episode","reward","success","steps"], episodes)
    save_csv("runs.csv", ["method","seed","reward","success_pct","seconds","episodes_or_sweeps"], runs)
    save_csv("summary.csv", ["method","runs","reward_mean","reward_sd","success_pct",
                             "success_sd_pp","seconds_mean","seconds_sd"], summaries)
    fig, ax = plt.subplots(figsize=(7,3), layout="constrained")
    ax.barh([r[0] for r in summaries], [r[2] for r in summaries],
            xerr=[r[3] or 0 for r in summaries], color=["#247B75","#375F97","#876246"])
    ax.set(xlabel="Undiscounted reward (mean ± sample SD across training seeds)",
           title="Final greedy policies on the fixed starting cell")
    fig.savefig(RESULTS / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
