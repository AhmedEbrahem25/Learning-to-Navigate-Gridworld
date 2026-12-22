# ملف المناقشة — Learning to Navigate Gridworld (AIE322 · Group 20)

> الملف ده لتحضير المناقشة بس (مش جزء من التسليم). كل واحد يذاكر **الجزء بتاعه + قسم "لازم كلنا نعرفه"**،
> لأن الـ brief بيقول: *Every member must explain the overall project and their own contribution.*
> المناقشة عليها **3 درجات** من 15.

---

## ترتيب العرض (حوالي 12–15 دقيقة)

| # | مين | الجزء | الوقت | متطلب الـ brief |
|---|---|---|---|---|
| 0 | أحمد إبراهيم | افتتاحية: المشكلة والفكرة العامة وهيكل الكود | 1 د | Overview |
| 1 | كريم | تصميم اللعبة والـ environment + Value Iteration | 3 د | Req 1 + Req 2.1 + 2.2a |
| 2 | أحمد إبراهيم | Q-learning + ربط الكود (integration) | 2.5 د | Req 2.2b + 2.3 + 2.4 |
| 3 | سليمان | REINFORCE + الـ demo/visualization | 2.5 د | Req 2.2c + 2.5 |
| 4 | محمود | التقييم والمقارنة على اللعبة الأصلية + sensitivity | 2.5 د | Req 3 |
| 5 | محمود | الـ Bonus (robustness) + الـ report | 3 د | Req 6 + Req 4 |

**الفريق 4 أعضاء** (كريم، أحمد إبراهيم، محمود، سليمان)، والتقسيم ده هو نفس اللي في `TEAM.md`. محمود عنده جزئين (4 و 5) لأن مسؤوليته في `TEAM.md` هي التقييم والـ bonus والـ report مع بعض.

**قبل المناقشة:** افتحوا الـ GIFs من `results/` جاهزة، وجهّزوا terminal في فولدر المشروع (الأوامر في آخر الملف).

---

## لازم كلنا نعرفه (الصورة الكاملة في دقيقة)

- **اللعبة:** Gridworld مقاسها 5×5. الـ agent بيبدأ من **S** (0,0) وعايز يوصل **G** (4,4). فيه حيطان `#` وعملة **C** بتدّي مكافأة مرة واحدة بس.
  ```
  S . . . C      right×4 ثم down×4  → 20 + 5 − 8 = 17  (الأحسن)
  . # # . .      down×4 ثم right×4  → 20     − 8 = 12
  . . . # .
  . # . . .
  . . . . G
  ```
- **الـ MDP:** state = `(row, col, coin_collected)` → **39** non-terminal state. Actions = up/right/down/left.
  Reward = **−1** لكل خطوة، **+5** أول مرة ناخد العملة، **+20** لما نوصل G. الحلقة بتخلص عند G أو بعد **50** خطوة (timeout = فشل).
- **التلت agents** (كلهم from scratch بالـ standard library، نفس الـ map ونفس الـ rewards ونفس γ = 0.95):
  - **Value Iteration** (Dynamic Programming) — محتاج الـ model.
  - **Q-learning** (Temporal Difference) — model-free، off-policy.
  - **REINFORCE with baseline** (Policy Gradient) — model-free، بيتعلم الـ policy مباشرةً.
- **النتيجة الأساسية:** 5 seeds لكل method، وكل policy اتقيّمت على 100 episode:
  VI = **17 / 100%** في ~0.7 ms · Q-learning = **17 / 100%** في ~31 ms · REINFORCE = **14 ± 2.74 / 100%** في ~53 ms.
- **الـ Bonus:** جمّدنا الـ 15 policy وجرّبناهم على 3 variants ماشافوهمش (بدايات جديدة، حركة بتتزحلق 20%، عملة أصغر). VI و Q-learning فضلوا 100%، REINFORCE وقع لـ **83.8%** في الـ new starts.
- **الخلاصة:** VI الأحسن والأسرع بس محتاج الـ model، Q-learning أحسن model-free، REINFORCE حساس للـ learning rate.
- **لو اتسألتوا "الـ brief بيقول 5 وانتو 4؟":** الفريق المؤكد 4، والشغل كله اتوزّع علينا الأربعة، وده مكتوب في `TEAM.md` وفي Table 7 في الـ report.

---

## الجزء 0 — أحمد إبراهيم: الافتتاحية (دقيقة)

**تقول:**
1. "المشروع بتاعنا إننا بنينا لعبة Gridworld صغيرة، وعرّفناها كـ RL problem، ودرّبنا عليها 3 agents من 3 عائلات مختلفة وقارنّاهم، وبعدين اختبرنا مدى قوتهم على تعديلات في اللعبة ماشافوهاش."
2. "اللعبة فيها طريقين بنفس الطول (8 خطوات)، واحد بياخد العملة (17 نقطة) وواحد لأ (12). فالسؤال مش بس هل الـ agent بيوصل، لكن هل بيتعلم الطريق **الأحسن**."
3. هيكل الكود (ورّيهم الـ repo):
   - `environment.py` اللعبة · `agents.py` التلت خوارزميات · `experiment.py` التدريب والتقييم
   - `robustness.py` الـ bonus · `sensitivity.py` تجربة الـ step size · `demo.py` العرض · `test_gridworld.py` الـ tests
4. "كل واحد فينا مسؤول عن جزء، وهنمشي بالترتيب: كريم هيبدأ بتصميم اللعبة."

---

## الجزء 1 — كريم: تصميم اللعبة والـ Environment + Value Iteration

**الملفات:** `environment.py`، `value_iteration()` في `agents.py`، `test_gridworld.py`، `results/map.png`

### اللي تشرحه
1. **الـ MDP** (ورّي `results/map.png`):
   - **State** = `(row, col, coin)`. ليه الـ coin flag؟ عشان العملة بتدفع مرة واحدة، فلو الـ state مكان بس، دخول خانة العملة مرة يدّي 5 ومرة 0 → الـ reward مش **Markov**. الـ flag بيحل المشكلة.
   - **39 state**: 25 خانة − 4 حيطان − الهدف (terminal) = 20 خانة، × 2 قيمة للـ flag = 40، ناقص حالة مستحيلة واحدة (واقف على العملة والـ flag = False).
   - **Actions**: 0 up, 1 right, 2 down, 3 left. لو اتحرك على حيطة أو برا الـ board يفضل مكانه وبيدفع −1 برضه.
   - **Rewards**: −1/خطوة (عشان يفضّل الطريق الأقصر)، +5 العملة، +20 الهدف.
   - **Termination**: G = terminal. الـ 50 خطوة = **truncation** (مش terminal حقيقي) ويتحسب فشل.
   - **Obstacles / Rewards / Goal** — التلاتة اللي الـ brief طالبهم موجودين.
2. **التصميم في طبقتين:**
   - `transition(state, action)` → دالة **pure و deterministic**، بترجع `(next_state, reward, goal)`. الـ VI بيخطط بيها مباشرةً.
   - `Gridworld` class فيه `reset()` و `step(action)` → `(state, reward, goal, timeout)`. ده الـ interface اللي الـ learners بيتدربوا بيه.
   - الميزة: الـ planner والـ learners بيشوفوا **نفس القواعد بالظبط** لأن `step()` بينادي `transition()`.
3. **الـ pseudocode / flowchart** موجود في الـ README (mermaid) وفي الـ report (Section 1).
4. **Value Iteration:**
   $$V_{k+1}(s)=\max_a\,[\,r+\gamma V_k(s')\,]$$
   - **Synchronous sweep**: كل الـ states بتتحدث من قيم الـ sweep اللي قبله.
   - قيمة الـ goal المستقبلية = 0 (terminal).
   - بيقف لما أكبر تغيير < 10⁻⁸ → خلص في **10 sweeps**.
   - الـ policy = greedy (argmax) على الـ backups.
   - الـ seed بيأثر بس على الـ initialization `V ~ U[−0.01, 0.01]`، وكل الـ 5 seeds وصلوا للـ 17.
5. **الـ tests** (`python -m unittest -v` → 8 tests OK): الحيطان والحدود، العملة مرة واحدة، الـ timeout عند 50، الـ planner بيجيب 17 في 8 خطوات.

### أرقام تحفظها
- 10 sweeps · ~0.7 ms · V(S) ≈ 11.52، ودي قيمة discounted. الـ return الفعلي 17.
- الـ residuals: 19 → 18.05 → … → 13.27 → 1.28 → **0**. أبعد state محتاجة 9 خطوات للهدف، فالقيم بتتنقل خطوة كل sweep وبتثبت بعد 9، والـ sweep العاشر بيأكد إن مفيش تغيير.

### أسئلة متوقعة
- **ليه Value Iteration مش Policy Iteration؟** أبسط، ومع 39 state بس بيتقارب في 10 sweeps، فمكانش فيه داعي لـ policy evaluation loop منفصل.
- **ليه γ = 0.95؟** يخلي المكافآت القريبة أهم شوية، ويضمن إن القيم finite. نفس الـ γ لكل الـ methods.
- **إيه الفرق بين terminal و truncation؟** G نهاية حقيقية (القيمة المستقبلية = 0). الـ 50 خطوة مجرد حد للتجربة، اللعبة نظرياً كانت هتكمل.
- **ليه VI مابيحتاجش episodes؟** لأنه عنده الـ model كامل (`transition`) فبيحسب لكل state مباشرةً من غير ما يجرّب.
- **عيب الـ VI؟** محتاج الـ model، ومش بيـ scale لو عدد الـ states كبير جداً.

---

## الجزء 2 — أحمد إبراهيم: Q-learning + Integration

**الملفات:** `q_learning()` في `agents.py`، `experiment.py`

### اللي تشرحه
1. **الفكرة:** model-free — مابيعرفش الـ `transition`، بيتعلم من التجربة (`env.step`) بس.
2. **المعادلة (off-policy TD):**
   $$Q(s,a)\leftarrow Q(s,a)+\alpha\,[\,r+\gamma\max_b Q(s',b)-Q(s,a)\,]$$
   - الـ TD target بياخد **أحسن** action في الـ state الجاية (max) حتى لو الـ agent فعلياً هيعمل random → ده معنى **off-policy**.
   - لو وصل الهدف: target = r بس (مفيش مستقبل).
   - لو حصل timeout: **بنسيب** الـ bootstrap term، لأن الـ timeout مش نهاية حقيقية. لو اعتبرناه terminal كان هيتعلم إن الخانة دي قيمتها صفر غلط.
3. **الـ exploration:** ε-greedy، الـ ε بتقل خطياً من **1.0 لـ 0.05** على أول 1000 episode، وبعدين ثابتة 0.05.
4. **الـ hyperparameters:** α = 0.2، γ = 0.95، 1500 episode، Q تبدأ أصفار، 5 seeds (0–4).
5. **بعد التدريب:** الـ policy اللي بتتقيّم = **greedy** على Q (من غير exploration).
6. **الـ integration (`experiment.py`):** لكل method ولكل seed:
   train (ومحسوب وقته) → freeze greedy policy → save JSON → evaluate 100 episode → CSVs وplots → يشغّل الـ bonus.
   كل الـ methods بتستخدم نفس الـ map ونفس الـ rewards ونفس الـ evaluation.

### أرقام تحفظها
- الـ 5 seeds كلهم **17 / 100%**، ~31 ms، 1500 episode.
- مش حساس للـ α: 0.05 و 0.2 و 0.5 كلهم جابوا 17 (Table 6).

### أسئلة متوقعة
- **الفرق بين Q-learning و SARSA؟** SARSA on-policy، بيستخدم الـ action اللي فعلاً هيتعمل في الـ target بدل الـ max.
- **ليه ε بتقل؟** في الأول محتاجين نستكشف، وفي الآخر عايزين نستغل اللي اتعلمناه.
- **ليه Q-learning لقى العملة كل مرة و REINFORCE لأ؟** الـ ε-greedy في الأول عشوائي تماماً فبيزور كل حاجة، والـ max في الـ target بينشر قيمة الـ +5 لورا.
- **ليه أبطأ من VI؟** VI بيحسب من الـ model مباشرة، Q-learning لازم يجرّب 1500 episode.
- **إزاي ضمنتوا إن المقارنة عادلة؟** نفس اللعبة ونفس الـ rewards ونفس γ ونفس الـ seeds ونفس الـ evaluation. الفرق الوحيد إن الـ budget مختلف بطبيعة كل method، فقارنّا بالـ wall-clock time.

---

## الجزء 3 — سليمان: REINFORCE + Demo

**الملفات:** `reinforce()` و `softmax()` في `agents.py`، `demo.py`، الـ GIFs في `results/`

### اللي تشرحه
1. **الفكرة:** بدل ما نتعلم قيم، بنتعلم الـ **policy نفسها** مباشرةً. لكل state 4 preferences θ، والـ policy = **softmax** عليهم.
2. **الخطوات:**
   1. نلعب episode كاملة بالـ policy العشوائية الحالية (**Monte Carlo**).
   2. نمشي من الآخر للأول ونحسب الـ return: $G_t = r_t + \gamma G_{t+1}$.
   3. نحدّث:
      $$\Delta\theta_{s_t,b}=\eta\,\gamma^t\,(G_t-B(s_t))\,[\mathbf{1}(a_t=b)-\pi(b\mid s_t)]$$
   - `[1(a=b) − π(b|s)]` = gradient الـ log-softmax.
   - **B(s)** = baseline = متوسط متحرك للـ return من الـ state دي (step 0.05). بيقلل الـ **variance** من غير ما يغيّر اتجاه الـ gradient.
   - η = 0.012، 1500 episode، 5 seeds.
3. **الـ exploration** جاية من الـ softmax sampling نفسه (مفيش ε).
4. **وقت التقييم** بناخد الـ action اللي احتمالها أعلى (greedy).
5. **النتيجة:** 100% وصول، بس 3 من 5 seeds (0، 1، 4) اتعلموا طريق الـ 12. السبب: **early commitment**. الـ actions اللي نجحت بدري بتزيد احتمالها وتقوّي بعضها، فالـ policy بتقفل على الطريق ده قبل ما تكتشف العملة.
6. **الـ Demo** (شغّله لايف):
   - `python demo.py --method "REINFORCE"` → بيطلع `Goal=True, moves=8, reward=12` ويعمل GIF.
   - `python demo.py --manual` → تلعب بنفسك بـ w/a/s/d.
   - الـ GIF: الأزرق الـ agent، الذهبي العملة، الأخضر الهدف.

### أرقام تحفظها
- 14.00 ± 2.74 · ~53 ms · seeds 2 و 3 = 17، الباقي = 12.
- مع lr = 0.003 **الـ 5 seeds** جابوا 17. يعني المشكلة في الـ step size مش في الـ method.

### أسئلة متوقعة
- **ليه الـ baseline مابيعملش bias؟** لأن متوسط `∇log π` تحت الـ policy = صفر، فطرح أي حاجة بتعتمد على الـ state بس مابيغيّرش الـ expected gradient.
- **ليه الـ γ^t في المعادلة؟** ده الـ policy gradient theorem للـ discounted objective (Sutton & Barto، فصل 13).
- **ليه REINFORCE أبطأ وأضعف هنا؟** Monte Carlo = high variance، وبيستنى الـ episode تخلص، وبيتعلم بس على الـ states اللي زارها.
- **Visualization بـ Pygame؟** الـ brief بيقول Pygame **أو** custom implementation. إحنا عملنا renderer بـ Pillow بيطلع GIFs، وفيه manual mode في الـ terminal.

---

## الجزء 4 — محمود: التقييم والمقارنة (اللعبة الأصلية)

**الملفات:** `experiment.py` (جزء الـ evaluation)، `sensitivity.py`، `results/summary.csv`، `runs.csv`، `convergence.png`، `comparison.png`

### اللي تشرحه
1. **الـ evaluation protocol:**
   - بعد التدريب الـ policy **بتتجمّد** (greedy) وتتقيّم على **100 episode** جديدة. مفيش أي update وقت التقييم.
   - نفس الـ setup لكل الـ methods: نفس البداية، نفس حد الـ 50 خطوة، نفس تعريف النجاح (يوصل G).
   - **5 training seeds** لكل method → بنبلّغ **mean ± sample SD** على الـ seeds.
   - ملاحظة مهمة: اللعبة الأصلية deterministic، فالـ 100 episode لنفس الـ policy متطابقين. الـ variability جاية من الـ seeds بس.
   - التقييم ماستخدمناهوش نختار seed أو checkpoint أو hyperparameter.
2. **الـ metrics** (اللي الـ brief طالبها):

   | Method | Return | Success | Training time |
   |---|---:|---:|---:|
   | Value Iteration | 17.00 ± 0.00 | 100% | 0.67 ± 0.16 ms |
   | Q-learning | 17.00 ± 0.00 | 100% | 31.27 ± 3.78 ms |
   | REINFORCE | 14.00 ± 2.74 | 100% | 53.49 ± 5.62 ms |

3. **الـ convergence** (`convergence.png`): شمال = reward vs. episode للـ learners (متوسط كل 50 episode على الـ 5 seeds)، يمين = الـ residual لكل sweep في الـ VI.
4. **مين الأحسن؟**
   - **الأحسن overall: Value Iteration.** نفس الـ return بتاع Q-learning وأسرع منه **40 مرة**، بس محتاج الـ model.
   - **أحسن model-free: Q-learning.** طابق الـ planner في الـ 5 runs.
   - REINFORCE أقل بـ 3 نقط في المتوسط لأن 3 runs فوّتوا العملة.
   - الـ 17 هي أعلى قيمة ممكنة (20 + 5 − 8)، فده **upper bound** بنتأكد بيه إن النتايج صح.
5. **تأثير الاختيارات** (Table 6، `sensitivity.py`، اتعمل **بعد** ما ثبّتنا الـ hyperparameters):
   - Q-learning مش حساس لـ α (0.05 / 0.2 / 0.5 → كله 17).
   - REINFORCE حساس جداً: lr 0.003 → 5/5 عملة، 0.012 → 2/5، 0.048 → 1/5.
   - **Reward design:** الـ −1 بيخلي الأقصر أحسن، والـ +5 هو الفرق الوحيد بين الطريقين.
   - **State representation:** من غير الـ coin flag الـ MDP مش Markov.

### أسئلة متوقعة
- **ليه success rate لوحده مش كفاية؟** الطريقين بيوصلوا في 8 خطوات، فالـ success مش هيفرّق بينهم. الـ return هو اللي بيبيّن مين أخد العملة.
- **إزاي قارنتوا الكفاءة والـ budget مختلف؟** بالـ wall-clock training time، وكمان سجّلنا عدد الـ sweeps/episodes.
- **ليه SD = 0 لـ VI و Q-learning؟** كل الـ 5 seeds جابوا نفس الـ policy المثالية واللعبة deterministic.
- **الـ limitations؟** map واحدة صغيرة، 5 seeds بس، الوقت بيختلف من جهاز لجهاز، والـ VI بيفترض model كامل.

---

## الجزء 5 — محمود: الـ Bonus (Robustness) + الـ Report

**الملفات:** `robustness.py`، `results/robustness_*.csv`، `robustness.png`، GIFs الـ failure، `REPORT.md/pdf`، `build_report.py`

### اللي تشرحه
1. **الهدف:** هل الـ agents بتشتغل لو اللعبة اتغيرت بطريقة ماشافوهاش في التدريب؟ (اختبار مش تدريب)
2. **الإجراء** (مطابق لنقط الـ brief a → e):
   - **a.** اتدربوا على اللعبة الأصلية بـ **5 seeds** لكل method → 15 policy.
   - **b.** 3 variants، كل واحد بيغيّر **عامل واحد بس**:
     - (i) **New starts**: البداية عشوائية من 18 خانة floor (توزيع الـ start states).
     - (ii) **Slippery moves**: 20% من الحركات بتلف 90° يمين أو شمال (الـ transition dynamics).
     - (iii) **Smaller coin**: العملة بـ +1 بدل +5 (الـ reward schedule).
     - نفس الـ state ونفس الـ actions → متوافق مع الـ policies. ماستخدمناهمش في تدريب ولا tuning.
   - **c.** **Freeze**: `robustness.py` بيقرا الـ JSON ويسأل الـ policy بس، مفيش retrain/fine-tune/re-plan. **100 episode لكل seed لكل condition** → 4 × 3 × 5 × 100 = **6000 episode**.
   - **d.** mean ± SD + الفرق (Δ) عن الـ baseline بتاع نفس الـ seed:

     | Method | Original | New starts | Slippery | Smaller coin |
     |---|---:|---:|---:|---:|
     | Value Iteration | 17.00 · 100% | 17.43 · 100% | 14.22 · 100% | 13.00 · 100% |
     | Q-learning | 17.00 · 100% | 17.42 · 100% | 14.22 · 100% | 13.00 · 100% |
     | REINFORCE | 14.00 · 100% | **6.03 · 83.8%** | 11.30 · 100% | 12.40 · 100% |

   - **e.** Reproducible: الـ evaluation seed = `10000 + 100 × training_seed + episode − 1` → كل الـ methods بتواجه **نفس** الـ test episodes. الـ configs والـ seeds والـ data كلها في `results/`.
3. **التفسير:**
   - **الأكثر robustness:** VI و Q-learning (تعادل). ماخسروش أي success.
   - **الأقل:** REINFORCE، خسر **16.2 نقطة مئوية** و 7.97 نقطة return في الـ new starts.
   - **الـ ranking اتغير؟** أيوه، في الـ success من تعادل تلاتي لتفوق اتنين.
   - **ليه الـ return زاد في الـ new starts؟** بعض البدايات أقرب للهدف.
   - **ليه الـ smaller coin قلّل 4 بالظبط؟** الـ policies اللي بتاخد العملة خسرت 5 − 1 = 4. REINFORCE خسر 1.6 بس لأن 2 من 5 بس كانوا بياخدوا العملة.
4. **حالتين فشل** (شغّل الـ GIFs):
   - **Episode 9** (seed 0): بيبدأ من (1,3)، بيروح يمين وبعدين شمال وبيفضل **يلف بين خانتين** → −50.
   - **Episode 39** (seed 0): بيبدأ من (0,3)، بياخد العملة وبعدين **يفضل يخبط في حرف الـ board** → −45.
   - **السبب:** REINFORCE اتدرب بس على الـ states اللي زارها من S، فالـ states التانية policy بتاعتها عشوائية تقريباً. الـ VI بيحدّث **كل** الـ states، والـ Q-learning استكشف كتير بالـ ε.
5. **الـ report** (`REPORT.pdf`) فيه الـ 7 sections المطلوبة: objective/game · MDP design · algorithms + equations · implementation + hyperparameters · evaluation + tables/plots · challenges/limitations/conclusion/references · team contribution table. 7 tables و 4 figures كلهم labeled.

### أسئلة متوقعة
- **ليه تغيّر عامل واحد بس في كل مرة؟** عشان نعرف إن أي تغيير في الأداء سببه العامل ده تحديداً.
- **إيه الفرق بين robustness test وتدريب تاني؟** مفيش أي update للـ policy، بنقيس بس.
- **إزاي تتأكد إن الـ policy متجمدة فعلاً؟** `robustness.py` مابيستوردش أي training function، بيقرا JSON ويعمل lookup بس.
- **هل REINFORCE بـ lr أصغر كان هيبقى أقوى؟** ممكن، بس ماجربناهوش على الـ variants عشان الـ variants ممنوع تتستخدم في الـ tuning.

---

## أوامر الـ Demo اللايف (من فولدر المشروع)

```powershell
.venv\Scripts\Activate.ps1
python -m unittest -v                     # 8 tests OK
python experiment.py                      # التدريب + التقييم + الـ bonus (~ثانية)
python demo.py --method "Value Iteration" # Goal=True, moves=8, reward=17
python demo.py --method "Q-learning"      # Goal=True, moves=8, reward=17
python demo.py --method "REINFORCE"       # Goal=True, moves=8, reward=12
python demo.py --method "REINFORCE" --condition "New starts" --seed 0 --episode 9    # -50
python demo.py --method "REINFORCE" --condition "New starts" --seed 0 --episode 39   # -45
python demo.py --manual                   # العب بنفسك w/a/s/d
```

كل الأوامر دي اتجرّبت على الجهاز (Python 3.13، 22-12-2026) وطلّعت نفس الأرقام اللي فوق بالظبط. الفرق الوحيد كان في أوقات التدريب.
