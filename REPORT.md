# Learning to Navigate Gridworld

Alamein International University · AIE322 Advanced Machine Learning · Fall 2026 · Group 20

## 1. Objective and game design

**Objective.** Build a small Gridworld game, specify it as a reinforcement learning problem, and train three agents from scratch on it: Value Iteration (dynamic programming), Q-learning (temporal difference) and REINFORCE (policy gradient). The three agents share the same reward design. We compare them on return, success rate and training cost, then test their frozen policies on three held-out variants of the game.

Can an agent learn to take a short route that also collects a coin? In this 5×5 game, two routes reach the same goal in eight moves. Four moves right followed by four down earn 17 points. Four down followed by four right earn 12. Measuring both success and return reveals which route an agent learned.

![Figure 1. The training map. S marks the start, C the coin, G the goal and dark cells are walls. Coordinates start at (0, 0) in the upper left. The solid line is the 17-point route with the coin; the dashed line is the 12-point route without it.](results/map.png)

**Table 1. The game as a reinforcement learning problem.** Transitions are deterministic; the pseudocode below gives the exact order of the rules.

| Component | Rule |
|---|---|
| Observation | (row, column, coin collected). The flag records whether the one-time pickup has already paid out. |
| Actions | Up, right, down and left. A wall or boundary keeps the agent in place. |
| Rewards | Each attempted move costs 1. The first coin pickup adds 5. Entering the goal adds 20. |
| Episode | Start at S without the coin. Reaching G ends the episode. Otherwise stop sampling after move 50 and count a timeout as a failure. |

**Environment pseudocode**

```text
RESET: set position to start, clear coin flag and move counter
STEP(action):
    propose a move; keep current position if blocked
    reward = -1
    if first coin pickup: set flag and add 5
    if at goal: add 20 and mark goal reached
    increment counter; truncate at 50 unless goal reached
    return (row, column, flag), reward, goal, truncated
```

The Manhattan distance from S to G is eight. A successful route earns at most 20 + 5 − 8 = 17 on the original map. This gives an independent check on the measured returns.

**Assumptions.**

- The game is fully observable and Markov: the observation (row, column, coin flag) is the complete state.
- Transitions on the training map are deterministic. Only the bonus "Slippery moves" variant adds randomness.
- The goal is the only terminal state. Reaching the 50-move limit truncates the episode, and the task itself could continue.
- The map, the coin position and the goal position are fixed. Only the bonus "New starts" variant changes the starting cell.
- The planner may query the exact model `transition()`. The two learners only observe sampled `step()` results.

## 2. Algorithms and training

All three methods use the same original map, action order, rewards and discount γ = 0.95. The code uses Python tables indexed by state. The planner receives the transition model. Q-learning and REINFORCE observe sampled moves from S.

### Value Iteration

A synchronous sweep updates every valid nonterminal state using the previous sweep's values. Future value at the goal is zero.

$$V_{k+1}(s)=\max_a\,[r+\gamma V_k(s')]$$

Stop when the largest absolute change is below 10⁻⁸ and choose an action maximizing the backup. For the five independent runs, each seed initializes state values uniformly in [−0.01, 0.01]. All five runs then apply the same exact model and converge to an optimal route from S. Only the initial estimates depend on the seed.

### Q-learning

Initialize the action values to zero. Choose a random action with probability ε and otherwise choose the largest action value. At zero-based episode e, ε = max(0.05, 1 − e/1000). After one sampled move, update the chosen state-action pair.

$$Q(s,a)\leftarrow Q(s,a)+0.2\,[r+\gamma\max_b Q(s',b)-Q(s,a)]$$

At the goal, the target is the immediate reward alone. At a time limit the algorithm retains its bootstrap term because the underlying navigation task could continue.

### REINFORCE

Start with four zero action preferences per state and sample from their softmax. After an episode, compute discounted return-to-go backwards from zero. The baseline B(s) is a running estimate of return from that state. It reduces variation in the update. For each action preference b, use:

$$\Delta\theta_{s_t,b}=0.012\,\gamma^t(G_t-B(s_t))[\mathbf{1}(a_t=b)-\pi(b\mid s_t)]$$

Use the action probabilities and baseline from before the update. Move the baseline 5% toward each observed return for future episodes. A timeout uses rewards observed through the cutoff.

**Implementation and budget.** `environment.py` defines the model and simulation. `agents.py` implements all updates from scratch. `experiment.py` fits the models and saves their policies. Both sampled learners train for 1,500 episodes for each seed 0–4. Planning stops at its convergence threshold. `robustness.py` replays fitted policies and `demo.py` animates their actions. `sensitivity.py` repeats training with other step sizes (Section 6).

**Table 2. Training setup and hyperparameters.** The hyperparameters were fixed before the reported runs. The held-out variants were not used to choose any setting.

| Setting | Value Iteration | Q-learning | REINFORCE |
|---|---|---|---|
| Discount γ | 0.95 | 0.95 | 0.95 |
| Training budget | Until max change < 10⁻⁸ (10 sweeps) | 1,500 episodes | 1,500 episodes |
| Step size | — | α = 0.2 | 0.012 (preferences), 0.05 (baseline) |
| Exploration | — | ε = max(0.05, 1 − e/1000) | Sampling from the softmax policy |
| Initialization | V ~ U[−0.01, 0.01] per seed | Q = 0 | θ = 0, B = 0 |
| Model access | Full transition model | Sampled steps from S | Sampled steps from S |
| Deployed policy | Greedy over backups | Greedy over Q | Most probable action |
| Training seeds | 0–4 | 0–4 | 0–4 |

**Method-specific differences.** The map, the reward function, γ, the action order, the 50-move limit and the evaluation protocol are the same for all three methods. A training budget cannot be equal across them: the planner sweeps every state of a known model, while the learners collect experience one episode at a time. We therefore compare the methods on wall-clock training time and also report sweeps and episodes. In Value Iteration the seed only sets the initial value estimates. In the two learners the seed also controls exploration.

## 3. Original-game evaluation

Freeze the final policy from every training run and evaluate it greedily for 100 fresh episodes. Ties follow up/right/down/left order. REINFORCE deploys its highest-probability action. No test episode selects a seed, a checkpoint or a hyperparameter. Fixed starts and deterministic transitions make all 100 trajectories for a given policy identical.

**Table 3. Original game, mean ± sample SD over five runs.** Success is the percentage reaching G within 50 moves. Time covers only the trainer call, with an initially empty transition cache.

| Method | Return | Success (%) | Training time (ms) |
|---|---:|---:|---:|
| Value Iteration | 17.00 ± 0.00 | 100 ± 0 | 0.67 ± 0.16 |
| Q-learning | 17.00 ± 0.00 | 100 ± 0 | 31.27 ± 3.78 |
| REINFORCE | 14.00 ± 2.74 | 100 ± 0 | 53.49 ± 5.62 |

![Figure 2. Frozen-policy return from S. Error bars show sample SD across five training runs.](results/comparison.png)

![Figure 3. Left, training rewards in successive 50-episode blocks averaged across five seeds. Right, the maximum value change per planning sweep for seed 0.](results/convergence.png)

Value Iteration and Q-learning attained the 17-point upper bound in every run. The planner finished in 10 sweeps including the final convergence check. REINFORCE seeds 2 and 3 collected the coin. Seeds 0, 1 and 4 learned an equally short route worth 12. Early successful actions on that route can reinforce each other. A sweep processes the whole model, whereas a training episode visits only its own trajectory.

**Which method performed best?** Under the selected metrics, Value Iteration and Q-learning tie on return (17.00) and success (100%). Value Iteration is the best overall on this task: it reached that result in about 0.7 ms with no sampled experience, more than 40 times faster than Q-learning. That advantage depends on having the exact model. Among the model-free methods, Q-learning was best. It matched the planner in all five runs, while REINFORCE averaged 3 points less because three of its five runs missed the coin.

## 4. Bonus experiment on unseen conditions

Use the same 15 frozen policies in four conditions. Each variant changes one rule. **New starts** samples uniformly from the 18 ordinary floor cells with an empty inventory. **Slippery moves** replaces the intended move with a perpendicular move 20% of the time, split equally left and right. **Smaller coin** reduces the first-pickup bonus from 5 to 1. The map, observation, action set, episode limit and goal definition stay the same.

Each method has five training seeds and 100 evaluation episodes per seed per condition, giving 6,000 episodes including the original controls. Evaluation seed = 10000 + 100 × training seed + episode number − 1. Methods share the same random test bank within a training seed. Report the mean and sample SD of the five per-seed means. On randomized variants this SD includes differences between test banks as well as policies.

**Table 4. Return and success under each condition.** Changes are paired differences from the same method's original baseline. Success changes are in percentage points (pp).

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

## 5. What transferred and what failed?

![Figure 4. Frozen-policy performance. Each point summarizes five runs of 100 episodes. Bars show one sample SD across runs.](results/robustness.png)

Value Iteration and Q-learning reached the goal in every tested condition. They tied on original, slippery and smaller-coin mean return. On new starts their unrounded means were 17.428 and 17.424. The observed 0.004-point gap is too small to support a general ranking. REINFORCE had the lowest mean return in all four conditions. The success ranking changed from a three-way tie to a two-way lead when the starting cell varied.

**Most robust method.** Value Iteration and Q-learning tie as the most robust. Neither lost any success in the three variants, and their return changes match to within the 0.004-point gap above. REINFORCE is the least robust. Under new starts it lost 16.2 percentage points of success and 7.97 points of return.

**Why rewards move.** Some new starts shorten the route to the goal, so average reward can rise. Slips cost extra moves even when the agent recovers. Reducing the coin value costs a coin-collecting policy exactly four points without changing its route. Only two of the five original REINFORCE policies collected it, explaining their smaller mean drop of 1.6 points.

### Two observed goal failures

Both examples use the frozen REINFORCE policy from seed 0 under New starts. Their coordinates, returns and test seeds can be checked in `results/robustness_episodes.csv`.

**Table 5. Two goal failures of the frozen REINFORCE policy (seed 0, New starts).**

| Episode / test seed | Observed behavior | Outcome |
|---|---|---|
| 9 / 10008 | Starts at (1, 3), moves right to (1, 4), then left. The same two actions repeat. | 50 moves, no coin, return −50. |
| 39 / 10038 | Starts at (0, 3), moves right onto the coin, then keeps choosing right at the board edge. | 50 moves, coin collected once, return −45. |

A policy can succeed from S while assigning poor actions elsewhere. Training concentrates experience along the routes it visits. The planner backs up every valid state and Q-learning explores during training. In slippery episode 69 (seed 0), even the planner needed 20 moves to finish with the coin, earning 5 instead of 17.

## 6. Challenges, design choices, limitations and conclusion

### Challenges

- **A reward that depends on history.** The coin pays out only once. With position alone, re-entering the coin cell would sometimes pay 5 and sometimes not, so the reward would not be Markov. Adding the coin flag to the state fixed this, at the cost of tracking two copies of each cell.
- **Two equally short routes.** Both routes take eight moves, so success rate alone cannot tell them apart. We report return alongside success, and the 17-point bound makes it clear which route an agent learned.
- **Handling the time limit.** A timeout is a truncation, not a terminal state. Q-learning keeps its bootstrap term at the cutoff, while REINFORCE can only use the rewards observed before it. Treating the cutoff as terminal would teach Q-learning that the cell where time ran out has no future value.
- **Early commitment in REINFORCE.** Policy-gradient updates make actions that already succeeded more likely. Three of five runs settled on the 12-point route, and the per-state baseline reduced update variance but did not prevent this.
- **Measuring variability in a deterministic game.** From S, every evaluation episode of a frozen policy is identical. On the original game, variability therefore comes only from the five training seeds. The randomized bonus variants add episode-level variation.

### How the design choices affected performance

**Reward design.** The −1 step cost makes shorter routes worth more, and the +20 goal reward makes finishing better than any amount of wandering. The +5 coin is the only difference between the two shortest routes. It is what separates 17 from 12, and it is why the "Smaller coin" variant costs coin-collecting policies exactly 4 points. A smaller coin would weaken the signal that pulls a learner toward the coin route.

**State representation.** The tabular state (row, column, coin flag) gives 39 non-terminal states. That is small enough for an exact sweep over every state and for exact tables in both learners. Without the flag, the environment would be partially observable, and the usual convergence guarantees for all three tabular methods, which assume a Markov state, would no longer hold.

**Hyperparameters.** After the main runs we repeated training with other step sizes on the original game only (`sensitivity.py`). The reported settings were already fixed and were not changed afterwards.

**Table 6. Step-size sensitivity, five seeds per setting.** Return is the frozen greedy policy's return from S (mean ± SD across seeds). Coin runs counts the runs that learned the 17-point route. The last column averages the final 100 training episodes, during which exploration was still active.

| Method | Setting | Return | Success (%) | Coin runs | Last-100 training reward |
|---|---|---:|---:|---:|---:|
| Q-learning | α = 0.05 | 17.00 ± 0.00 | 100 | 5 / 5 | 16.46 |
| Q-learning | α = 0.2 (used) | 17.00 ± 0.00 | 100 | 5 / 5 | 16.52 |
| Q-learning | α = 0.5 | 17.00 ± 0.00 | 100 | 5 / 5 | 16.52 |
| REINFORCE | lr = 0.003 | 17.00 ± 0.00 | 100 | 5 / 5 | 15.38 |
| REINFORCE | lr = 0.012 (used) | 14.00 ± 2.74 | 100 | 2 / 5 | 13.73 |
| REINFORCE | lr = 0.048 | 13.00 ± 2.24 | 100 | 1 / 5 | 12.97 |

Q-learning was insensitive to α across this range: decaying ε exploration found the coin in every run. REINFORCE was sensitive. A smaller step size kept the policy stochastic for longer, and all five runs then found the coin route. A larger one committed faster and usually to the 12-point route. This suggests that REINFORCE's lower original return comes mainly from its step size, not from a limit of the method. Its robustness on the variants was not re-tested with the smaller step size, because the variants must not guide tuning.

### Limitations

Five fits and one small map limit generalization. The variants test one start distribution, one slip probability and one coin value. Timing depends on the machine; planning also assumes full model access. Reported success describes the evaluated episodes. Reward scales differ across the two coin schedules. The sensitivity check varies one step size per learner on the original game and was run after the main results.

### Conclusion

All three agents solved the original game in every run. Value Iteration was the fastest and reached the optimal return, but it needs the model. Q-learning matched the planner's original return and kept perfect observed success on every held-out test. REINFORCE solved the original game across seeds, but it often learned the lower-return route, and its failures from unseen starts show why training only from S leaves other states poorly learned.

## 7. Team contributions and references

**Table 7. Group 20 responsibilities.** The team confirmed four members. The results below were checked automatically. TEAM.md links the artifacts and records individually documented contributions.

| Student / ID | Assigned responsibility | Evidence |
|---|---|---|
| Kareem Mahmoud Shehatah Mohamed Ali Awad / 23101440 | Game rules, environment tests and Value Iteration | All five planner runs reached 17 points in ten sweeps. Collision and coin tests passed. |
| Ahmed Ebrahem Hamdy Abdelzaher Algharib / 23102354 | Q-learning and code integration | Recorded commits 100abb2 and 112fa00 cover the original code, report and results. |
| Mahmoud Emad Mohamed Mohamed Awad / 23101474 | Bonus experiments, comparison and report | Provided the revised brief and team roster. Table 4 covers 6,000 frozen-policy trials. |
| Mohamed Soliman Mohamed Abdelhamid Habib / 23101462 | REINFORCE, failure analysis and demo | Saved replays show a two-cell loop (-50) and a blocked move after pickup (-45). |

### Reproducing the evidence

Run `python -m unittest -v` and then `python experiment.py` from the repository root. To repeat only the frozen-policy evaluation, run `python robustness.py`. `python sensitivity.py` regenerates Table 6, and `python build_report.py` rebuilds this PDF from REPORT.md. The 15 saved policies, raw episode records, per-seed metrics and aggregate tables are in `results/`. Training time is specific to each run. The README includes commands to replay both failure cases.

### References

1. Sutton, R. S. and Barto, A. G. (2018). Reinforcement Learning: An Introduction, 2nd ed. MIT Press. Chapters 4, 6 and 13.

2. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning, 8, 229–256.

3. Alamein International University. AIE322 Advanced Machine Learning Project, Fall 2026 course brief and optional robustness challenge.
