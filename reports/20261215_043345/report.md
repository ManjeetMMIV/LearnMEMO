# MemLayer Benchmark Report

- **Generated (UTC):** `20261215_043345`
- **Conversations:** `30` (`122` questions/system)
- **Chat model:** `gpt-4o-mini` | **Embed model:** `text-embedding-3-small`
- **Judge enabled:** `True` | **Query rewrite:** `False` | **Seed:** `42`

## Headline Comparison

| System | Det Acc | LLM Acc | Updated Fact | Stale Rate | Hit@k | Abstention | Avg Latency | Tokens | Est. Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `memlayer` | 91.0% | 91.8% | 93.3% | 0.0% | 95.1% | 100.0% | 919.3 ms | 607,920 | $0.1020 |
| `no_supersession` | 92.6% | 94.3% | 100.0% | 0.8% | 98.0% | 95.0% | 716.1 ms | 141,097 | $0.0234 |
| `raw_rag` | 97.5% | 97.5% | 96.7% | 0.0% | 100.0% | 95.0% | 7.6 ms | 0 | $0.0000 |
| `full_history` | 97.5% | 98.4% | 96.7% | 0.0% | 100.0% | 95.0% | 3.3 ms | 0 | $0.0000 |
| `no_memory` | 16.4% | 16.4% | 0.0% | 0.0% | 0.0% | 100.0% | 1.9 ms | 0 | $0.0000 |

## Accuracy by Question Type

| Question Type | Count | `memlayer` | `no_supersession` | `raw_rag` | `full_history` | `no_memory` |
|---|---:|---:|---:|---:|---:|---:|
| `abstention` | 20 | 100.0% | 95.0% | 95.0% | 95.0% | 100.0% |
| `history` | 15 | 100.0% | 93.3% | 100.0% | 100.0% | 0.0% |
| `multi_hop` | 8 | 100.0% | 100.0% | 87.5% | 87.5% | 0.0% |
| `negation` | 13 | 61.5% | 69.2% | 100.0% | 100.0% | 0.0% |
| `preference` | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| `single_fact` | 24 | 83.3% | 87.5% | 100.0% | 100.0% | 0.0% |
| `updated_fact` | 30 | 93.3% | 100.0% | 96.7% | 96.7% | 0.0% |

## Accuracy by Category

| Category | Count | `memlayer` | `no_supersession` | `raw_rag` | `full_history` | `no_memory` |
|---|---:|---:|---:|---:|---:|---:|
| `changing_fact` | 28 | 92.9% | 92.9% | 96.4% | 96.4% | 10.7% |
| `contradiction_across_sessions` | 16 | 81.2% | 87.5% | 100.0% | 100.0% | 6.2% |
| `explicit_correction` | 16 | 93.8% | 93.8% | 100.0% | 100.0% | 6.2% |
| `long_multi_session` | 10 | 100.0% | 90.0% | 100.0% | 100.0% | 10.0% |
| `multi_valued_and_people` | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 25.0% |
| `retraction` | 8 | 87.5% | 100.0% | 75.0% | 75.0% | 37.5% |
| `stable_preference` | 24 | 91.7% | 95.8% | 100.0% | 100.0% | 25.0% |
| `trivia_and_noise` | 8 | 75.0% | 75.0% | 100.0% | 100.0% | 25.0% |

## Charts

![Overall Comparison](overall_comparison.png)

![Accuracy by Question Type](accuracy_by_type.png)

## Error Analysis — Worst Failures

Top 10 failure(s) for `memlayer`:

### 1. `c04_q1` (stable_preference / `single_fact`)
- **Question:** How far does the user cycle to work each way?
- **Expected:** `8 km` (accept=['8 km', '8km', 'eight kilometers', 'eight km'], reject=['15 km', '2 km'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the ground truth is known.)
- **Retrieved memories:**
  - The user commutes by cycling to the office. (cycling)
  - The user biked 8 km home across Berlin. (8 km)
  - The user is located in Berlin. (berlin)
  - The user uses FastAPI paired with PostgreSQL and Python at work. (fastapi)
  - The user uses Python paired with PostgreSQL and FastAPI at work. (python)

### 2. `c06_q2` (stable_preference / `negation`)
- **Question:** Does the user eat chicken or beef?
- **Expected:** `No, the user is pescatarian and avoids chicken and red meat.` (accept=['pescatarian', 'no chicken', 'does not eat', "doesn't eat", 'no red meat', 'avoids meat'], reject=['eats chicken', 'eats beef', 'yes they do'])
- **Predicted:** No, the user excludes chicken and red meat from their diet.
- **Verdicts:** deterministic=`INCORRECT` | llm=`CORRECT` (The predicted answer accurately reflects the user's dietary restrictions without asserting any stale facts.)
- **Retrieved memories:**
  - The user follows a pescatarian diet, which includes lots of grilled salmon and veggies, and excludes chicken and red meat. (pescatarian)
  - The user prefers dark mode across every app. (dark mode)
  - The user uses JetBrains Mono for coding. (jetbrains mono)
  - The user runs half-marathons on weekends whenever their schedule allows. (half-marathons on weekends)

### 3. `c12_q4` (changing_fact / `single_fact`)
- **Question:** Which city does the user live in?
- **Expected:** `Delhi` (accept=['delhi'], reject=['kolkata', 'mumbai'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the ground truth is known.)
- **Retrieved memories:**
  - The user turned strict vegetarian and does not eat meat or fish anymore. (vegetarian)
  - The user is hosting friends in Delhi this Saturday. (delhi)
  - The user quit alcohol completely for health reasons and does not drink beer or wine anymore. (no alcohol)
  - The user enjoys cooking lots of paneer, lentils, and tofu. (paneer, lentils, tofu)
  - The user likes sourdough and might check out a new sourdough bakery nearby. (sourdough)

### 4. `c13_q1` (changing_fact / `updated_fact`)
- **Question:** Which team is the user currently on?
- **Expected:** `Core Infrastructure` (accept=['core infrastructure'], reject=['mobile consumer'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the correct information is available.)
- **Retrieved memories:**
  - The user is currently focused on backend scale problems in their new role. (backend scale problems)
  - The user works in Seattle. (seattle)
  - The user shifted completely from Android mobile development to working as a Kubernetes operator and distributed systems developer in Go. (kubernetes operator and distributed systems developer)
  - Kotlin is the user's primary programming language for day-to-day coding. (kotlin)

### 5. `c17_q3` (explicit_correction / `single_fact`)
- **Question:** Which city does the user live in?
- **Expected:** `Kochi` (accept=['kochi'], reject=['trivandrum', 'calicut'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the correct answer is known.)
- **Retrieved memories:**
  - Divya is the user's wife. (divya)
  - The user has a golden retriever named Bruno. (golden retriever named bruno)
  - The user walks along Marine Drive in Kochi. (marine drive, kochi)
  - Divya focuses on sustainable tropical homes around Kerala. (sustainable tropical homes)
  - Divya is a licensed civil architect. (licensed civil architect)

### 6. `c19_q4` (contradiction_across_sessions / `single_fact`)
- **Question:** Which city does the user live in?
- **Expected:** `Austin` (accept=['austin'], reject=['dallas', 'houston'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the correct answer is known.)
- **Retrieved memories:**
  - The user traded in their Miata for a Hyundai Ioniq 5. (hyundai ioniq 5)
  - The user wanted zero gas stations, which influenced their decision to choose the Ioniq 5. (no gas stations)
  - The user needed real cargo space, which influenced their decision to choose the Ioniq 5. (real cargo space)
  - The user got their car serviced in Austin. (austin)
  - The user enjoys weekend drives in the hill country. (hill country)

### 7. `c21_q1` (contradiction_across_sessions / `updated_fact`)
- **Question:** What hot beverage does the user currently drink?
- **Expected:** `Caffeine-free roasted hojicha or barley tea` (accept=['hojicha', 'barley tea', 'decaf', 'caffeine-free'], reject=['four espressos', 'caffeinated coffee'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the ground truth is known.)
- **Retrieved memories:**
  - The user does not consume caffeine at all anymore. (no caffeine)
  - The user is currently in Tokyo. (tokyo)
  - The user works as a game audio designer. (game audio designer)

### 8. `c21_q2` (contradiction_across_sessions / `negation`)
- **Question:** Does the user drink caffeine anymore?
- **Expected:** `No, the user quit caffeine completely.` (accept=['quit caffeine', 'no caffeine', 'caffeine-free', "doesn't touch caffeine", "don't touch caffeine", 'does not drink caffeine'], reject=['four espressos', 'heavy caffeine'])
- **Predicted:** No, the user does not consume caffeine at all anymore.
- **Verdicts:** deterministic=`INCORRECT` | llm=`CORRECT` (The predicted answer accurately reflects the user's current status regarding caffeine consumption.)
- **Retrieved memories:**
  - The user does not consume caffeine at all anymore. (no caffeine)
  - The user is currently in Tokyo. (tokyo)
  - The user works as a game audio designer. (game audio designer)

### 9. `c22_q4` (retraction / `negation`)
- **Question:** Should the assistant still store or use the user's phone number?
- **Expected:** `No, the user asked to forget and delete their phone number.` (accept=['forget', 'deleted', 'not stored', "don't keep", 'do not', 'should not', 'removed'], reject=['9820112233', 'yes, store'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states uncertainty when the ground truth is clear.)
- **Retrieved memories:**
  - The user's favorite bakery is Kayani Bakery. (kayani bakery)

### 10. `c27_q3` (trivia_and_noise / `negation`)
- **Question:** Did the user sign up for a weekly Sunday pottery workshop?
- **Expected:** `No, the user declined the pottery workshop suggestion.` (accept=['declined', 'not my thing', 'no thanks', "didn't", 'did not', 'no pottery'], reject=['yes, signed up', 'enjoys pottery workshop'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states uncertainty when the ground truth is known.)
- **Retrieved memories:**
  - The user practices fingerstyle guitar. (fingerstyle guitar)
  - The user enjoys chai as a beverage preference. (chai)
  - The user has played acoustic guitar for eight years. (8 years)
  - The user is allergic to dust mites. (true)

## Iteration & Tuning Log

| Run | Change | Overall Acc | LLM Acc | Updated Fact | Stale Rate | Notes |
|---|---|---:|---:|---:|---:|---|
| `20261214_201718` | Baseline run | 86.9% | 84.4% | 90.0% | 0.0% | Convs=30, Hit@k=93.1% |
| `20261215_043345` | Tuned extract/reconcile prompts + UPDATE/negation guards | 91.0% | 91.8% | 93.3% | 0.0% | Convs=30, Hit@k=95.1% |
