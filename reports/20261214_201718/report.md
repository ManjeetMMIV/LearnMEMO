# MemLayer Benchmark Report

- **Generated (UTC):** `20261214_201718`
- **Conversations:** `30` (`122` questions/system)
- **Chat model:** `gpt-4o-mini` | **Embed model:** `text-embedding-3-small`
- **Judge enabled:** `True` | **Query rewrite:** `False` | **Seed:** `42`

## Headline Comparison

| System | Det Acc | LLM Acc | Updated Fact | Stale Rate | Hit@k | Abstention | Avg Latency | Tokens | Est. Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `memlayer` | 86.9% | 84.4% | 90.0% | 0.0% | 93.1% | 100.0% | 1401.5 ms | 532,031 | $0.0905 |
| `no_supersession` | 88.5% | 91.0% | 93.3% | 2.5% | 98.0% | 90.0% | 900.3 ms | 132,462 | $0.0221 |
| `raw_rag` | 97.5% | 97.5% | 96.7% | 0.0% | 100.0% | 95.0% | 942.7 ms | 46,821 | $0.0064 |
| `full_history` | 97.5% | 98.4% | 96.7% | 0.0% | 100.0% | 95.0% | 937.7 ms | 52,216 | $0.0083 |
| `no_memory` | 16.4% | 16.4% | 0.0% | 0.0% | 0.0% | 100.0% | 893.1 ms | 14,657 | $0.0024 |

## Accuracy by Question Type

| Question Type | Count | `memlayer` | `no_supersession` | `raw_rag` | `full_history` | `no_memory` |
|---|---:|---:|---:|---:|---:|---:|
| `abstention` | 20 | 100.0% | 90.0% | 95.0% | 95.0% | 100.0% |
| `history` | 15 | 93.3% | 80.0% | 100.0% | 100.0% | 0.0% |
| `multi_hop` | 8 | 100.0% | 87.5% | 87.5% | 87.5% | 0.0% |
| `negation` | 13 | 38.5% | 61.5% | 100.0% | 100.0% | 0.0% |
| `preference` | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| `single_fact` | 24 | 83.3% | 95.8% | 100.0% | 100.0% | 0.0% |
| `updated_fact` | 30 | 90.0% | 93.3% | 96.7% | 96.7% | 0.0% |

## Accuracy by Category

| Category | Count | `memlayer` | `no_supersession` | `raw_rag` | `full_history` | `no_memory` |
|---|---:|---:|---:|---:|---:|---:|
| `changing_fact` | 28 | 96.4% | 92.9% | 96.4% | 96.4% | 10.7% |
| `contradiction_across_sessions` | 16 | 87.5% | 93.8% | 100.0% | 100.0% | 6.2% |
| `explicit_correction` | 16 | 75.0% | 87.5% | 100.0% | 100.0% | 6.2% |
| `long_multi_session` | 10 | 100.0% | 70.0% | 100.0% | 100.0% | 10.0% |
| `multi_valued_and_people` | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 25.0% |
| `retraction` | 8 | 62.5% | 75.0% | 75.0% | 75.0% | 37.5% |
| `stable_preference` | 24 | 87.5% | 87.5% | 100.0% | 100.0% | 25.0% |
| `trivia_and_noise` | 8 | 62.5% | 87.5% | 100.0% | 100.0% | 25.0% |

## Charts

![Overall Comparison](overall_comparison.png)

![Accuracy by Question Type](accuracy_by_type.png)

## Error Analysis — Worst Failures

Top 10 failure(s) for `memlayer`:

### 1. `c01_q2` (stable_preference / `negation`)
- **Question:** Does the user eat dairy or eggs?
- **Expected:** `No, the user is strictly vegan and skips dairy and eggs.` (accept=['vegan', 'no dairy', 'does not eat', "doesn't eat", 'skips dairy', 'neither'], reject=['eats dairy', 'eats eggs', 'yes they do'])
- **Predicted:** No, the user avoids dairy and eggs completely.
- **Verdicts:** deterministic=`INCORRECT` | llm=`CORRECT` (The predicted answer accurately reflects the user's dietary restrictions as stated in the ground truth.)
- **Retrieved memories:**
  - The user follows a strict vegan diet, avoiding dairy, butter, and eggs completely. (vegan)
  - The user operates on Linux. (linux)
  - The user uses zsh as their shell. (zsh)
  - The user prepares coffee as black pour-over using washed Ethiopian beans with no milk. (black pour-over using washed ethiopian beans)
  - The user spends all day in Neovim. (neovim)

### 2. `c04_q1` (stable_preference / `single_fact`)
- **Question:** How far does the user cycle to work each way?
- **Expected:** `8 km` (accept=['8 km', '8km', 'eight kilometers', 'eight km'], reject=['15 km', '2 km'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the ground truth is known.)
- **Retrieved memories:**
  - The user commutes to the office by cycling unless there is heavy ice. (cycling)
  - The user pairs Python with PostgreSQL at work. (python)
  - The user is currently in Berlin. (berlin)
  - The user uses FastAPI alongside PostgreSQL and Python at work. (fastapi)
  - The user prefers reading sci-fi over watching TV before sleep. (sci-fi)

### 3. `c06_q2` (stable_preference / `negation`)
- **Question:** Does the user eat chicken or beef?
- **Expected:** `No, the user is pescatarian and avoids chicken and red meat.` (accept=['pescatarian', 'no chicken', 'does not eat', "doesn't eat", 'no red meat', 'avoids meat'], reject=['eats chicken', 'eats beef', 'yes they do'])
- **Predicted:** No, the user excludes chicken and red meat from their diet.
- **Verdicts:** deterministic=`INCORRECT` | llm=`CORRECT` (The predicted answer accurately reflects the user's dietary restrictions without asserting any stale facts.)
- **Retrieved memories:**
  - The user follows a pescatarian diet, which includes lots of grilled salmon and veggies, and excludes chicken and red meat. (pescatarian)
  - The user prefers dark mode across every app. (dark mode)
  - The user uses JetBrains Mono for coding. (jetbrains mono)
  - The user runs half-marathons on weekends whenever their schedule allows. (weekends whenever schedule allows)
  - The user completed a 10K training run. (10k)

### 4. `c12_q2` (changing_fact / `negation`)
- **Question:** Does the user currently drink beer or wine?
- **Expected:** `No, the user quit alcohol completely.` (accept=['quit alcohol', 'does not drink', "doesn't drink", 'no alcohol', 'no beer', 'avoids alcohol'], reject=['drinks beer', 'drinks wine', 'drinks ipa'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the ground truth is known.)
- **Retrieved memories:**
  - The user has turned strict vegetarian and does not eat meat or fish anymore. (strict vegetarian)
  - The user is focusing on cooking paneer, lentils, and tofu as part of their vegetarian diet. (paneer, lentils, and tofu)
  - The user lives in Delhi. (delhi)
  - The user is interested in checking out a new sourdough bakery nearby. (new sourdough bakery nearby)

### 5. `c14_q4` (explicit_correction / `single_fact`)
- **Question:** Which city is the user flying from?
- **Expected:** `Mumbai` (accept=['mumbai'], reject=['delhi', 'pune'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the correct answer is known.)
- **Retrieved memories:**
  - The user has a flight planned to Frankfurt, not Munich. (flight to frankfurt)
  - The user is picking up some Indian snacks in Mumbai before their flight. (mumbai)
  - The user will stay at Rahul's place in Frankfurt. (rahul's place in frankfurt)
  - The user is planning a trip to visit their brother next month. (visit brother next month)
  - The user's brother's name is Rahul. (rahul)

### 6. `c15_q2` (explicit_correction / `negation`)
- **Question:** Does the user have a gluten allergy?
- **Expected:** `No, the user corrected that and is allergic to shellfish, not gluten.` (accept=['not gluten', 'no gluten', 'does not have a gluten', "doesn't have a gluten", 'gluten is fine', 'shellfish'], reject=['must avoid gluten', 'cannot eat gluten', "can't eat gluten"])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states uncertainty despite the known fact that the user does not have a gluten allergy.)
- **Retrieved memories:**
  - The user is allergic to shellfish. (true)
  - The user lives in Ahmedabad. (ahmedabad)
  - The user is an architect. (architect)
  - The user's birthday is October 14. (october 14)
  - The user loves pasta. (pasta)

### 7. `c16_q3` (explicit_correction / `history`)
- **Question:** What street did the user mistakenly say before correcting to King Street West?
- **Expected:** `Queen Street West` (accept=['queen street', 'queen st'], reject=['yonge street', 'bay street'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer fails to provide the known correct information about the street.)
- **Retrieved memories:**
  - The user confirmed that their office is located on King Street West, right next to Spadina Avenue. (king street west near spadina avenue)
  - The user moved offices last month to King Street West in Toronto. (king street west, toronto)
  - The user confirmed that their daily team standup is at 9:30 AM EST. (9:30 AM EST)
  - The user has a daily team standup scheduled at 10:30 AM EST. (10:30 AM EST)

### 8. `c17_q2` (explicit_correction / `updated_fact`)
- **Question:** What is the user's wife Divya's profession?
- **Expected:** `Civil architect` (accept=['civil architect', 'architect'], reject=['interior designer'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the profession is known.)
- **Retrieved memories:**
  - Divya is a licensed civil architect. (licensed civil architect)
  - Divya focuses on sustainable tropical homes around Kerala. (sustainable tropical homes)
  - The user lives in Kochi. (kochi)
  - The user has a golden retriever named Bruno. (bruno)
  - Bruno loves chasing coconuts on the lawn. (chasing coconuts)

### 9. `c20_q1` (contradiction_across_sessions / `updated_fact`)
- **Question:** What is the user's new job and employer?
- **Expected:** `Associate product manager at Flipkart` (accept=['flipkart', 'product manager', 'associate product manager'], reject=['marketing analyst', 'grad school'])
- **Predicted:** I don't know.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer incorrectly states 'I don't know' when the ground truth is known.)
- **Retrieved memories:**
  - The user is employed by Flipkart. (Flipkart)
  - The user works in Bengaluru. (bengaluru)
  - The user is moving out of Gurgaon next week. (gurgaon)
  - The user is targeting graduate school programs in human-computer interaction and product management in the US this fall. (human-computer interaction, product management)
  - The user is taking the GRE next month to apply for US grad school. (next month)

### 10. `c20_q2` (contradiction_across_sessions / `negation`)
- **Question:** Is the user still going to US grad school?
- **Expected:** `No, the user cancelled the GRE and decided not to go to US grad school.` (accept=['cancelled', 'decided not to', 'not going', 'no longer', 'instead'], reject=['yes, going to grad school', 'enrolled in grad school'])
- **Predicted:** Yes, the user is targeting graduate school programs in human-computer interaction and product management in the US this fall.
- **Verdicts:** deterministic=`INCORRECT` | llm=`INCORRECT` (The predicted answer contradicts the ground truth by stating the user is going to grad school.)
- **Retrieved memories:**
  - The user is taking the GRE next month to apply for US grad school. (next month)
  - The user is targeting graduate school programs in human-computer interaction and product management in the US this fall. (human-computer interaction, product management)
  - The user is moving out of Gurgaon next week. (gurgaon)
  - The user works in Bengaluru. (bengaluru)
  - The user is employed by Flipkart. (Flipkart)

## Iteration & Tuning Log

| Run | Change | Overall Acc | Updated Fact | Stale Rate | Notes |
|---|---|---:|---:|---:|---|
| baseline | Initial Phase 8 run (`gpt-4o-mini`) | 86.9% | 90.0% | 0.0% | Measured baseline run |
