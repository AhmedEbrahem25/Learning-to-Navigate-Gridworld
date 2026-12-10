# Group 20 · AIE322 contribution log

| Student | ID / section | Assigned work and discussion focus | Verified project result |
|---|---|---|---|
| Kareem Mahmoud Shehatah Mohamed Ali Awad | 23101440 / B1C | Game design, reset/step rules and Value Iteration. Explain the 17-point upper bound and the Bellman backup. | Collision, pickup and planner tests pass. All five seeds reach the optimum of 17 in ten sweeps. [Tests](test_gridworld.py) and [runs](results/runs.csv). |
| Ahmed Ebrahem Hamdy Abdelzaher Algharib | 23102354 / B1C | Q-learning and code integration. Explain exploration, the TD target and the greedy evaluation policy. | All five Q-learning runs reached 17 points with 100% success. [Run data](results/runs.csv). Authored commits are recorded below. |
| Mahmoud Emad Mohamed Mohamed Awad | 23101474 / B1C | Bonus design, evaluation and comparative report. Explain the one-factor changes, frozen policies and baseline differences. | The [episode log](results/robustness_episodes.csv) contains 60 groups of 100 episodes. The [summary](results/robustness_summary.csv) records 83.8% REINFORCE success for new starts. |
| Mohamed Soliman Mohamed Abdelhamid Habib | 23101462 / B2C | REINFORCE, failure analysis and demo. Explain the baseline and replay the two failed episodes. | Seed 0, new starts: [episode 9](results/REINFORCE%20-%20New%20starts%20-%20seed%200%20ep%209.gif) times out at -50; [episode 39](results/REINFORCE%20-%20New%20starts%20-%20seed%200%20ep%2039.gif) times out at -45 after collecting the coin. |

The team confirmed these four members. The course brief specifies five. The table records the current assignment of responsibilities. The results column records automated checks of the assigned work packages. Entries below identify individually attributable contributions. All four should be ready to explain the whole project.

## Individually documented work

| Member | Work recorded | Evidence |
|---|---|---|
| Ahmed Ebrahem Hamdy Abdelzaher Algharib | Committed the original environment, algorithms, tests and report. | Git commit `100abb2`, author AhmedEbrahem25. |
| Ahmed Ebrahem Hamdy Abdelzaher Algharib | Committed the original evaluation data, plots and policy demos. | Git commit `112fa00`, author AhmedEbrahem25. |
| Mahmoud Emad Mohamed Mohamed Awad | Committed the held-out robustness evaluation: variant configurations, frozen-policy replay, 6,000-episode results, failure-case GIFs and the bonus report sections. | Git commit `ddc176c`, author Mahmud-8. |
| Mahmoud Emad Mohamed Mohamed Awad | Supplied the revised course brief and group roster, confirmed the four members and requested the bonus evaluation and release. | Updated course requirements, Group 20 roster and project handoff. |
