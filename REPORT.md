---
title: "Learning to Navigate Gridworld"
subtitle: "AIE322 · Advanced Machine Learning | Alamein International University"
geometry: margin=0.8in
fontsize: 11pt
---

## Objective and game

Can three reinforcement-learning methods find an eight-move route that collects a coin as well as reaching the goal? A 5×5 grid gives a hand-checkable benchmark. Moving four times right and four times down earns 17. Moving four times down and four times right earns 12. Success rate alone cannot distinguish the two behaviors.

**Figure 1. Game map.** S is the starting cell, C is the coin, G is the terminal goal, and # is a wall. Rows and columns are zero-indexed.

```text
S . . . C
. # # . .
. . . # .
. # . . .
. . . . G
```

The observable state is (row, column, coin collected). The coin flag distinguishes returning to the coin cell from collecting it for the first time. Actions up, right, down and left have deterministic outcomes. The map is fixed and the agent starts at S without the coin. Each attempt costs one point, including attempts to enter walls or leave the board. A first pickup adds five and arrival at G adds twenty. Collection is optional. Reaching G terminates the task. A 50-move sampling limit truncates a rollout for training or evaluation. The start-to-goal Manhattan distance is eight, so 17 is an upper bound on undiscounted reward and the upper route attains it.

**Environment pseudocode**

```text
RESET: restore start position, coin flag = false, steps = 0
STEP(action):
    propose neighboring cell; stay in place if blocked
    charge one point; award five for the first coin pickup
    mark goal and award twenty if the new position is G
    increment steps; truncate at 50 if the goal was not reached
    return new state, reward, goal, truncated
```

## Methods and implementation

All learners use discount $\gamma=0.95$. Tables start at zero. The shared environment supplies the same transitions, rewards and action order to all three. Training code appears in `agents.py`, transition logic in `environment.py`, evaluation in `experiment.py`, and policy replay in `demo.py`.

**Value Iteration.** Given the transition model, compute each synchronous sweep using $V_{k+1}(s)=\max_a[r+\gamma V_k(s')]$, with future value zero at the goal. Stop when the maximum absolute change falls below $10^{-8}$. Extract the action with the largest backed-up value. One sweep updates every valid nonterminal state. The planner has access to the map dynamics.

**Q-learning.** Sample moves with an epsilon-greedy policy. Update the visited pair with $Q(s,a)\leftarrow Q(s,a)+0.2[r+\gamma\max_b Q(s',b)-Q(s,a)]$. A goal has zero continuation value. A time limit interrupts sampling and keeps the bootstrap term. Exploration decreases as $\epsilon=\max(0.05,1-e/1000)$ at zero-based episode index $e$.

**REINFORCE.** Sample each action from a state-specific softmax. After each trajectory, compute the discounted return-to-go $G_t=r_t+\gamma G_{t+1}$ backward from zero. For each action logit $b$, apply

$$\Delta\theta_{s_t,b}=0.012\,\gamma^t(G_t-B(s_t))[\mathbf{1}(a_t=b)-\pi(b\mid s_t)].$$

The action probabilities and baseline used by the gradient are frozen for the trajectory. A state-wise exponential average uses step size 0.05 to update the baseline for future episodes. Truncated trajectories use the observed rewards through the cutoff.

## Evaluation protocol

Train Q-learning and REINFORCE for 1,500 episodes per seed (0–4). Run deterministic Value Iteration once. Freeze each final policy and run 100 additional evaluation episodes from the same start. Evaluate greedily, breaking ties in up/right/down/left order. REINFORCE thus deploys its highest-probability action. No evaluation episode selects a checkpoint or seed. These are fresh rollouts on a known layout. A deterministic frozen policy repeats its route, so uncertainty is measured across independently trained policies. Training time covers the trainer call with the transition cache initially empty and excludes plotting and evaluation.

**Table 1. Frozen-policy evaluation.** Entries report means and sample SD across training runs. The deterministic planner has one timing observation.

| Method | Runs | Reward | Success | Training time (ms) |
|---|---:|---:|---:|---:|
| Value Iteration | 1 | 17 | 100% | 0.53 |
| Q-learning | 5 | 17 ± 0 | 100% ± 0 pp | 22.67 ± 0.62 |
| REINFORCE | 5 | 14 ± 2.74 | 100% ± 0 pp | 41.27 ± 4.47 |

![Figure 2. Final reward. Error bars show between-seed sample SD when available.](results/comparison.png){width=85%}

![Figure 3. Left: training reward in non-overlapping 50-episode blocks, averaged across five seeds. Right: maximum absolute value change per planning sweep.](results/convergence.png){width=100%}

## Interpretation and limitations

Value Iteration achieved the maximum reward after 10 sweeps, including the final zero-change check. Q-learning matched the optimum for all five seeds. REINFORCE reached the goal on every evaluation episode. Seeds 0, 1 and 4 each earned 12, while seeds 2 and 3 earned 17. The five-point gap corresponds to the coin bonus on equally short routes. The step cost makes extra moves expensive and creates a preference for short paths. As exploration decreases, Q-learning's training behavior can still differ from its greedy deployment policy. REINFORCE can strengthen an early successful route that misses the coin.

The small, deterministic map favors exhaustive planning. Sweep counts and sampled episodes measure different work. The reported timings describe this implementation and machine. Five training seeds give limited evidence about variability, and repeated rollouts from the fixed start give no evidence about new layouts. With a different bonus, exploration schedule or learning rate, the ordering could change. No hyperparameter sensitivity study was conducted.

## Team contribution record

**Table 2. Proposed division of work.** Actual names, work and evidence must be supplied by the five participants. The technical baseline and first experiment were prepared with Codex assistance.

| Member slot | Assigned work | Evidence to record |
|---|---|---|
| 1 | Game design, environment and testing | Map review and transition test |
| 2 | Planning implementation and analysis | Bellman check and convergence trace |
| 3 | Q-learning implementation and analysis | TD check and seed results |
| 4 | REINFORCE implementation and analysis | Gradient check and route comparison |
| 5 | Evaluation, demonstration and integration | Reproduction record and figures |

The accompanying TEAM.md provides the dated contribution log and discussion assignments.

## Conclusion

Value Iteration and Q-learning recovered the maximum attainable reward in this experiment. The planner used fewer milliseconds with full model access. REINFORCE learned to navigate successfully across seeds, with variable coin collection. Reporting both return and success reveals that difference.

## References

1. Sutton, R. S. and Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press. Chapters 4, 6 and 13.
2. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8, 229–256.
3. Alamein International University. *AIE322 Advanced Machine Learning Project*, Fall 2026 course brief.
