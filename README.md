# Learning to Navigate Gridworld

Alamein International University · AIE322 Advanced Machine Learning · Fall 2026

Three tabular agents navigate a 5×5 game with walls, a coin and a goal. An eight-move route with the coin earns 17 points. Another eight-move route earns 12. The bonus tests how well the same policies work when the rules change.

![Value Iteration follows the optimal route from S](results/Value%20Iteration.gif)

## Run locally

Verified with Python 3.13.9, Matplotlib 3.10.9 and Pillow 12.0.0. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

The experiment fits all three methods with seeds 0–4 on the original game, saves 15 greedy policies and generates the original and bonus results. Training times vary by machine. To rerun just the held-out evaluation using the supplied policies:

```sh
python robustness.py
```

The step-size sensitivity check (report Table 4) and the report PDF are rebuilt separately:

```sh
python sensitivity.py
python -m pip install "reportlab>=4,<5"
python build_report.py
```

## Play and replay

```sh
python demo.py --manual
python demo.py --method "Value Iteration"
python demo.py --method "Q-learning"
python demo.py --method "REINFORCE"
python demo.py --method "REINFORCE" --condition "New starts" --seed 0 --episode 9
python demo.py --method "REINFORCE" --condition "New starts" --seed 0 --episode 39
```

Manual controls are W (up), D (right), S (down), A (left) and Q (quit). Each policy replay prints the outcome and saves its animation in `results/`. The last two commands reproduce the [two-cell loop](results/REINFORCE%20-%20New%20starts%20-%20seed%200%20ep%209.gif) and the [blocked move after pickup](results/REINFORCE%20-%20New%20starts%20-%20seed%200%20ep%2039.gif). Available conditions are Original, New starts, Slippery moves and Smaller coin.

## Project files and evidence

| File | Contents |
|---|---|
| `environment.py` | Map, transition model, reset/step interface and optional environment changes |
| `agents.py` | Value Iteration, Q-learning and softmax REINFORCE, implemented from scratch |
| `experiment.py` | Original-game training, timing, convergence, evaluation and policy export |
| `robustness.py` | Three variant configurations, evaluation seeds, frozen replay, means, sample SDs and baseline differences |
| `sensitivity.py` | Post-hoc step-size check for Q-learning and REINFORCE on the original game ([results](results/sensitivity.csv)) |
| `build_report.py` | Builds `REPORT.pdf` from `REPORT.md` with ReportLab |
| `demo.py`, `test_gridworld.py` | Manual play, GIF replay and checks of the original and modified rules |
| [Report](REPORT.pdf) · [Team log](TEAM.md) | Design, equations, comparisons, limitations and contribution record |
| [Core results](results/summary.csv) · [Convergence](results/convergence.png) | Original results across five training runs. Per-run, episode and training histories are in the same folder. |
| [Bonus table](results/robustness_summary.csv) · [Plot](results/robustness.png) | Twelve method/condition comparisons with baseline differences |
| [Bonus episodes](results/robustness_episodes.csv) · [Per-seed metrics](results/robustness_runs.csv) | 6,000 episodes across 60 groups. The original controls also appear in `evaluation.csv`. |
| `results/*.json`, `results/policies/*.json` | Seed-0 policies and the policies for seeds 1–4, respectively |

## للمناقشة

- **ليه الحالة فيها معلومة عن العملة؟** لو رجعت لنفس الخانة بعد جمع العملة، حركة الدخول ليها مش هتديك المكافأة مرة تانية. المكان لوحده مش كفاية عشان تعرف المكافأة.
- **إزاي حسبنا أحسن نتيجة؟** أقل طريق من البداية للهدف ٨ حركات. مع العملة يبقى المجموع ٢٠ للهدف + ٥ للعملة − ٨ للحركات = ١٧.
- **إيه الفرق بين الطرق؟** الـValue Iteration عارف قواعد الحركة وبيحسب قيمة كل خانة. الـQ-learning بيحدّث قيمة الحركة بعد كل خطوة. الـREINFORCE بيستنى نهاية الحلقة ويزوّد احتمال الحركات اللي جابت عائد أعلى من المتوقع من الخانة.
- **ليه عملنا ٥ seeds للـValue Iteration؟** غيّرنا تقديرات القيم الأولية بس. كل تشغيل حسب نفس قواعد اللعبة ووصل لنفس المكافأة المثلى من نقطة البداية.
- **إزاي اختبرنا البونص؟** ثبّتنا الحركة المختارة لكل حالة بعد التدريب. بعد كده غيّرنا البداية، أو احتمالات الحركة، أو قيمة العملة، كل تغيير لوحده. لو عدّلنا السياسة وقت الاختبار، مش هنعرف السياسة الأصلية استحملت التغيير قد إيه.
- **إيه اللي كشفه تغيير البداية؟** الـREINFORCE وصل من البداية الأصلية في كل مرة. لما بدأناه من خانات تانية نجاحه نزل لـ٨٣٫٨٪. افتح فيديو الحلقة ٩ وورّي إزاي بيفضل رايح جاي بين نفس الخانتين لحد ما الـ٥٠ حركة يخلصوا.
- **ليه بنعرض النجاح والعائد مع بعض؟** ممكن اتنين يوصلوا في نفس عدد الحركات وواحد بس ياخد العملة. كمان في حالة الانزلاق الوكيل ممكن يوصل بعد حركات زيادة، فيقل العائد رغم إن الحلقة ناجحة.
- **ليه الـREINFORCE جاب ١٤ بس في المتوسط؟** ٣ من الـ٥ تشغيلات اتعلموا الطريق اللي من غير عملة (١٢ نقطة). في `sensitivity.py` لما صغّرنا الـlearning rate لـ0.003 الخمسة لقوا طريق العملة (١٧). معنى كده إن المشكلة غالبًا من الـstep size مش من الطريقة نفسها. التجربة دي اتعملت بعد النتايج الأساسية ومغيّرناش بيها أي إعداد.
