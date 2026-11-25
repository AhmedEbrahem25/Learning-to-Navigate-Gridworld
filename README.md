# Learning to Navigate Gridworld

Alamein International University · AIE322 Advanced Machine Learning

Three tabular agents learn to navigate the same 5×5 map. Two eight-move routes reach the goal. The upper route also earns the coin bonus.

![Value Iteration, seed-independent optimal route](results/Value%20Iteration.gif)

## Run locally

Tested with Python 3.12. From the repository root, run:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py --manual
python experiment.py
python demo.py --method "Value Iteration"
python demo.py --method "Q-learning"
python demo.py --method "REINFORCE"
```

Manual controls are W (up), D (right), S (down), A (left), Q (quit). The other demo commands render animated GIFs in `results/` from saved seed-0 policies. They can also run before retraining. Running the experiment regenerates the CSVs, plots and policies. Wall-clock timing varies by machine.

## Project files

| File | Responsibility |
|---|---|
| `environment.py` | Map, pure transition model, episode API |
| `agents.py` | Three algorithms, including all parameter updates |
| `experiment.py` | Fixed training protocol, evaluation, timings, plots |
| `demo.py` | Manual game and learned-policy visualizations |
| `test_gridworld.py` | Transition, termination and planner checks |
| [Report](REPORT.pdf) | Design, equations, results, limitations and team roles |
| [Team log](TEAM.md) | Five proposed work packages and evidence log |
| [Results](results/) | Per-episode data, per-run metrics, summaries and figures |

## Demonstration and discussion

1. Play eight moves along the top row and right edge. Predict each reward.
2. Compare the saved Value Iteration and REINFORCE animations. Explain why both seed-0 agents reach the goal in eight steps and earn different totals.
3. Use the convergence figure to distinguish a planning sweep from a sampled episode. Use the seed-level table to explain which finding reproduced across training runs.

Before submitting, every member should record their actual contributions and prepare to explain the full experiment. Confirm the submission date with the instructor: the supplied Fall 2026 brief prints 12 December 2025.
