<div align="center">

# Learning to Navigate Gridworld

**Dynamic programming, temporal-difference learning and policy gradients, built from scratch on one small game and tested on rules they never saw.**

![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-matplotlib%20%C2%B7%20pillow-17665F)
![Algorithms](https://img.shields.io/badge/algorithms-from%20scratch-1F3A4A)
![Course](https://img.shields.io/badge/AIE322-Advanced%20Machine%20Learning-98613E)

Alamein International University · Faculty of Computer Science & Engineering · Fall 2026 · Group 20

[**Report (PDF)**](REPORT.pdf) · [Results](results/) · [Team log](TEAM.md)

</div>

<table>
<tr>
<td align="center"><img src="results/Value%20Iteration.gif" width="240" alt="Value Iteration replay"><br><b>Value Iteration</b><br>17 points · coin route</td>
<td align="center"><img src="results/Q-learning.gif" width="240" alt="Q-learning replay"><br><b>Q-learning</b><br>17 points · coin route</td>
<td align="center"><img src="results/REINFORCE.gif" width="240" alt="REINFORCE replay"><br><b>REINFORCE</b> (seed 0)<br>12 points · skips the coin</td>
</tr>
</table>

## Contents

- [The game](#the-game)
- [The three agents](#the-three-agents)
- [Results](#results)
- [Bonus: robustness to unseen rules](#bonus-robustness-to-unseen-rules)
- [How to run](#how-to-run)
- [Repository layout](#repository-layout)
- [Reproducibility](#reproducibility)
- [Team](#team)
- [References](#references)

## The game

An agent starts at **S** on a 5×5 grid and must reach the goal **G**. Walls (`#`) block movement, and a coin (**C**) pays out once. Two routes reach the goal in the minimum eight moves. Only one of them collects the coin.

```text
S . . . C        right ×4, then down ×4  →  20 + 5 − 8 = 17 points  (optimal)
. # # . .        down ×4, then right ×4  →  20     − 8 = 12 points
. . . # .
. # . . .
. . . . G
```

| Component | Design |
|---|---|
| **State** | `(row, column, coin_collected)`. The coin flag keeps the reward Markov. 39 non-terminal states. |
| **Actions** | Up, right, down, left. Moving into a wall or off the board leaves the agent in place. |
| **Reward** | −1 per move, +5 for the first coin pickup, +20 for entering G |
| **Termination** | Reaching G ends the episode. After 50 moves it is truncated and counted as a failure. |
| **Interface** | `reset() → state` and `step(action) → (state, reward, goal, timeout)` |

```mermaid
flowchart LR
    A[step action] --> B{Wall or edge?}
    B -- yes --> C[stay in place]
    B -- no --> D[move]
    C --> E[reward = −1]
    D --> E
    E --> F{First visit to C?}
    F -- yes --> G[+5, set coin flag]
    F -- no --> H{Reached G?}
    G --> H
    H -- yes --> I[+20, episode ends]
    H -- no --> J{50 moves?}
    J -- yes --> K[timeout, failure]
    J -- no --> L[continue]
```

## The three agents

All three are written with the Python standard library only ([`agents.py`](agents.py)). They share the same map, rewards, action order and discount factor γ = 0.95.

| | Value Iteration | Q-learning | REINFORCE |
|---|---|---|---|
| **Family** | Dynamic programming | Temporal difference | Policy gradient |
| **Needs the model?** | Yes | No | No |
| **Update** | Bellman optimality backup | Off-policy TD, α = 0.2 | Monte Carlo + per-state baseline, lr = 0.012 |
| **Exploration** | — | ε-greedy, 1.0 → 0.05 over 1,000 episodes | Softmax sampling |
| **Budget** | Until max change < 10⁻⁸ (10 sweeps) | 1,500 episodes | 1,500 episodes |

$$V_{k+1}(s)=\max_a\,[r+\gamma V_k(s')]$$

$$Q(s,a)\leftarrow Q(s,a)+\alpha\,[r+\gamma\max_b Q(s',b)-Q(s,a)]$$

$$\Delta\theta_{s_t,b}=\eta\,\gamma^t\,(G_t-B(s_t))\,[\mathbf{1}(a_t=b)-\pi(b\mid s_t)]$$

## Results

Five training seeds per method. Each frozen greedy policy is evaluated for 100 episodes. Values are mean ± sample SD across seeds.

| Method | Return | Success | Training time |
|---|---:|---:|---:|
| Value Iteration | **17.00 ± 0.00** | **100%** | **0.67 ± 0.16 ms** |
| Q-learning | **17.00 ± 0.00** | **100%** | 31.27 ± 3.78 ms |
| REINFORCE | 14.00 ± 2.74 | **100%** | 53.49 ± 5.62 ms |

<p align="center"><img src="results/convergence.png" width="760" alt="Training convergence"></p>

- **Best overall: Value Iteration.** It reaches the 17-point optimum more than 40× faster than Q-learning, but it needs the exact transition model.
- **Best model-free method: Q-learning.** It matched the planner in all five runs.
- **REINFORCE** always reached the goal, but three of its five runs locked onto the 12-point route. A post-hoc [step-size check](results/sensitivity.csv) shows that with lr = 0.003 all five runs find the coin, so the gap comes from the step size, not from the method.

## Bonus: robustness to unseen rules

The 15 trained policies are **frozen** and replayed on three held-out variants. Each variant changes exactly one factor. None of them is used for training or tuning. That gives 100 episodes per seed per condition, 6,000 episodes in total.

| Variant | What changes |
|---|---|
| **New starts** | Start uniformly on any of the 18 floor cells |
| **Slippery moves** | 20% of moves turn 90° left or right |
| **Smaller coin** | Coin pays +1 instead of +5 |

| Method | Original | New starts | Slippery moves | Smaller coin |
|---|---:|---:|---:|---:|
| Value Iteration | 17.00 · 100% | 17.43 · 100% | 14.22 · 100% | 13.00 · 100% |
| Q-learning | 17.00 · 100% | 17.42 · 100% | 14.22 · 100% | 13.00 · 100% |
| REINFORCE | 14.00 · 100% | **6.03 · 83.8%** | 11.30 · 100% | 12.40 · 100% |

<p align="center"><img src="results/robustness.png" width="640" alt="Robustness results"></p>

**Most robust:** Value Iteration and Q-learning (tied), with no loss of success in any variant. **Least robust:** REINFORCE, which loses 16.2 percentage points of success when it starts away from S. Its policy is only trained along the routes it visited. Two replayed failures show it [looping between two cells](results/REINFORCE%20-%20New%20starts%20-%20seed%200%20ep%209.gif) and [pushing into the board edge after the coin](results/REINFORCE%20-%20New%20starts%20-%20seed%200%20ep%2039.gif).

<details>
<summary>Full table with standard deviations and baseline changes</summary>

| Method | Condition | Return ± SD | Success % ± SD | Δ return | Δ pp |
|---|---|---:|---:|---:|---:|
| Value Iteration | Original | 17.00 ± 0.00 | 100 ± 0 | 0.00 | 0.0 |
| Value Iteration | New starts | 17.43 ± 0.20 | 100 ± 0 | +0.43 | 0.0 |
| Value Iteration | Slippery moves | 14.22 ± 0.10 | 100 ± 0 | −2.78 | 0.0 |
| Value Iteration | Smaller coin | 13.00 ± 0.00 | 100 ± 0 | −4.00 | 0.0 |
| Q-learning | Original | 17.00 ± 0.00 | 100 ± 0 | 0.00 | 0.0 |
| Q-learning | New starts | 17.42 ± 0.20 | 100 ± 0 | +0.42 | 0.0 |
| Q-learning | Slippery moves | 14.22 ± 0.10 | 100 ± 0 | −2.78 | 0.0 |
| Q-learning | Smaller coin | 13.00 ± 0.00 | 100 ± 0 | −4.00 | 0.0 |
| REINFORCE | Original | 14.00 ± 2.74 | 100 ± 0 | 0.00 | 0.0 |
| REINFORCE | New starts | 6.03 ± 4.94 | 83.8 ± 7.79 | −7.97 | −16.2 |
| REINFORCE | Slippery moves | 11.30 ± 2.41 | 100 ± 0 | −2.70 | 0.0 |
| REINFORCE | Smaller coin | 12.40 ± 0.55 | 100 ± 0 | −1.60 | 0.0 |

Source: [`results/robustness_summary.csv`](results/robustness_summary.csv)

</details>

## How to run

Everything runs on a normal laptop in a few seconds. There's no GPU and no internet needed after installing.

### 1. Requirements

- **Python 3.13.** Check with `python --version` (on Windows you can also use `py -3.13 --version`).
- **Git**, to clone the repository. You can also download it as a ZIP from GitHub.

### 2. Get the code

```sh
git clone https://github.com/AhmedEbrahem25/Learning-to-Navigate-Gridworld
cd Learning-to-Navigate-Gridworld
```

### 3. Create a virtual environment and install the dependencies

The algorithms use only the standard library. Matplotlib is used for the plots and Pillow for the GIFs.

<table>
<tr><th>Windows (PowerShell)</th><th>macOS / Linux</th></tr>
<tr><td>

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

</td><td>

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

</td></tr>
</table>

> If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process Bypass` once in that window. Alternatively, skip activation and call `.venv\Scripts\python.exe` directly.

### 4. Check that everything works

```sh
python -m unittest -v
```

Expected: `Ran 8 tests ... OK`. The tests check walls, the one-time coin, the 50-move timeout, the planner's 17-point route and the three variants.

### 5. Run the experiments

| Command | What it does | Time | Writes to `results/` |
|---|---|---|---|
| `python experiment.py` | Trains Value Iteration, Q-learning and REINFORCE on 5 seeds each, evaluates them, draws the plots, saves the 15 policies and runs the bonus | ~1 s | `summary.csv`, `runs.csv`, `evaluation.csv`, `training.csv`, `*.png`, `policies/`, `robustness_*.csv` |
| `python robustness.py` | Bonus only: replays the **saved** frozen policies on the 3 unseen variants (6,000 episodes) | ~1 s | `robustness_summary.csv`, `robustness_runs.csv`, `robustness_episodes.csv`, `robustness.png` |
| `python sensitivity.py` | Step-size check for report Table 6 (prints one line per setting) | ~1 s | `sensitivity.csv` |

The results are deterministic. Every CSV, figure and GIF comes out identical on every machine; only the training-time column differs.

### 6. Watch or play the game

```sh
python demo.py --method "Value Iteration"     # replay a learned policy → results/Value Iteration.gif
python demo.py --method "Q-learning"
python demo.py --method "REINFORCE"
python demo.py --manual                       # play yourself: w/a/s/d then Enter, q to quit
```

Replay one of the bonus failure cases:

```sh
python demo.py --method "REINFORCE" --condition "New starts" --seed 0 --episode 9    # loops, -50
python demo.py --method "REINFORCE" --condition "New starts" --seed 0 --episode 39   # stuck at the edge, -45
```

| Option | Values | Default |
|---|---|---|
| `--method` | `Value Iteration`, `Q-learning`, `REINFORCE` | `Value Iteration` |
| `--condition` | `Original`, `New starts`, `Slippery moves`, `Smaller coin` | `Original` |
| `--seed` | `0`–`4` (training seed of the policy) | `0` |
| `--episode` | `1`–`100` (which test episode of that condition) | `1` |
| `--manual` | play with the keyboard instead of a policy | off |

Each replay prints `Goal=…, moves=…, reward=…` and saves its GIF to `results/`.

### 7. Rebuild the PDF report (optional)

```sh
python -m pip install "reportlab>=4,<5"
python build_report.py                        # REPORT.md → REPORT.pdf
```

`build_report.py` uses the Calibri, Cambria and Consolas fonts from Windows. On other systems, read `REPORT.md` or the PDF that is already in the repository.

### Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not found, or opens the Microsoft Store (Windows) | Use `py -3.13` instead of `python`, or install Python from python.org and tick "Add to PATH" |
| `No module named matplotlib` / `PIL` | The virtual environment is not active. Activate it (step 3) or run `.venv\Scripts\python.exe …` |
| `FileNotFoundError` for a policy in `demo.py` | Run `python experiment.py` first to recreate `results/policies/` |
| The GIF does not animate in VS Code | Open it in a browser or in the Windows Photos app |

## Repository layout

```text
├── environment.py       Map, pure transition model, reset/step simulator, variant switches
├── agents.py            Value Iteration, Q-learning, REINFORCE (standard library only)
├── experiment.py        Training, timing, evaluation, convergence plots, policy export
├── robustness.py        Variant configs, evaluation seeds, frozen-policy replay, Δ vs baseline
├── sensitivity.py       Post-hoc step-size check on the original game
├── demo.py              Manual play and GIF replay
├── test_gridworld.py    Unit tests for the rules, the planner and the variants
├── build_report.py      REPORT.md → REPORT.pdf
├── REPORT.md / .pdf     Full written report
├── TEAM.md              Contribution log
├── DISCUSSION.md / .pdf Discussion preparation, one part per member (Arabic)
├── OPEN_DELIVERABLES.bat  Windows one-click: set up, test, replay, open the deliverables
├── deliverables.html    One page with the four deliverables
└── results/
    ├── summary.csv, runs.csv, evaluation.csv, training.csv     original game
    ├── robustness_summary.csv, _runs.csv, _episodes.csv         bonus (6,000 episodes)
    ├── sensitivity.csv                                          step-size check
    ├── *.png, *.gif                                             figures and replays
    └── *.json, policies/*.json                                  15 frozen policies (seed 0; seeds 1–4)
```

## Reproducibility

- **Seeds.** Training seeds are 0–4. Each evaluation episode uses seed `10000 + 100 × training_seed + episode − 1`, so all methods face the same test episodes.
- **Frozen policies.** All 15 policies are saved as JSON. `robustness.py` only loads and queries them and never updates them.
- **Determinism.** A fresh clone reproduces every CSV, figure and GIF exactly. Only the wall-clock training times change from machine to machine.

## Team

| Member | Responsibility |
|---|---|
| Kareem Mahmoud Shehatah Mohamed Ali Awad | Game rules, environment tests, Value Iteration |
| Ahmed Ebrahem Hamdy Abdelzaher Algharib | Q-learning, code integration |
| Mahmoud Emad Mohamed Mohamed Awad | Bonus experiments, comparison, report |
| Mohamed Soliman Mohamed Abdelhamid Habib | REINFORCE, failure analysis, demo |

The evidence for each member's work is in [TEAM.md](TEAM.md).

## References

1. Sutton, R. S. and Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press. Chapters 4, 6 and 13.
2. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8, 229–256.
