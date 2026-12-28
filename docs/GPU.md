# GPU self-play

## Setup and operation

Use Python 3.12 and a CUDA 12.9 compatible NVIDIA driver. Run from the repository root in PowerShell.

```powershell
python -m venv .venv
$py = '.venv\Scripts\python.exe'
& $py -m pip install --only-binary=:all: -r requirements.txt -r requirements-gpu.txt
.\start-gpu.ps1 -DashboardOnly
```

The [dashboard](http://127.0.0.1:10005/) runs independently of training. [Play](../README.md#play) uses NumPy for CPU inference and holds each bot’s weights fixed for the match.

## Local network

The launcher reads optional settings from `dashboard.local.json`, which Git ignores. Without a LAN interface the service listens only on loopback. Use a trusted network. Anyone on the subnet can read training results and replays over plain HTTP.

```json
{
  "Interface": "10.23.45.6/24",
  "Hostname": "cardtable",
  "Port": 10005
}
```

Replace the example address and prefix with the adapter’s own values. The optional hostname advertises a .local name via mDNS. Command-line values take precedence. Use `-LoopbackOnly` to start without LAN settings. Restart the web service to change its listeners. Both listeners share the same Play rooms and database.

## Training

Use a new name for each run and separate seeds for training and evaluation. The timed launcher accepts 1M, 3M and 12M models.

```powershell
.\start-gpu.ps1 -Name test01 -Model 3M -Tables 8192 -Seed 7007 -EvalSeed 8311 -Hours 1
Get-Content runs/test01/status.json
Get-Content runs/logs/test01-train.log -Tail 5
```

For a custom comparison, supply a JSON plan to `python gpu_train.py`. Give each variant a fresh name. Set `match_cap` to 64 and use `dashboard: true` for the main training view. Keep pilots separate. Run `python -m tools.report_gpu --matches-only` to check paired results.

Create `runs/<name>/STOP` for a final evaluation of the whole comparison, or `runs/STOP-GPU` to stop all workers that watch that flag. Workers check between batches. Allow time for the final evaluation. Never start a second worker on the same folder.

Two rotating optimizer files retain FP32 weights, both Adam moments and the update counter. To resume from checkpoint K, verify that the update count matches `resume-{K % 2}.npz` before using that file with `restore_optimizer` enabled. A model file alone starts a fresh optimizer.

## Echo

`python gpu_train.py plans/echo.json` requires the frozen Wild20M #27, Guide #15 and Drift #15 runs. The [base plan](../plans/echo.json) targets 500M matches. Echo has 19,549,328 parameters and plays all four seats at 8,000 tables. It learns from match outcomes without a teacher, bid penalties or partner labels. The plan’s meld guide applies to evaluation opponents.

For a fresh installation without frozen opponents, run a copy with the rules bot for evaluation. This leaves the training policy unchanged. Play uses the run named `Echo` after its first trained checkpoint. Only run this example if `runs/Echo` is absent.

```powershell
$plan = Get-Content plans/echo.json -Raw | ConvertFrom-Json
$plan.PSObject.Properties.Remove('benchmarks')
$plan.rules_bot = $true
$plan.previous = $false
New-Item -ItemType Directory -Force runs | Out-Null
$plan | ConvertTo-Json -Depth 6 | Set-Content runs/standalone.json -Encoding ASCII
& $py gpu_train.py runs/standalone.json
```

`relative-match-768-plus-63x256-v1` keeps the live hand's 768 state features and adds one 256-feature record per earlier hand, newest first. Each record stores all four bids or passes, dealer, bidder, trump, public meld and scores, trick counts, leaders, the 48 plays by seat and the last winner. The two private four-card packets are visible only to their participants, sorted with duplicates intact. The network sees seats relative to the actor. Memory resets every match.

The GPU projects up to 63 records into the first 1,024 hidden units with a learned linear map initialized at zero. The records are scaled by the inverse square root of their count. Four projections per table serve all 61 actions of the next hand. During training each shuffled sample looks up only completed hands using its original table, seat and turn. The map accounts for 16,515,072 parameters. The remaining 3,034,256 form the same current-hand network as Wild.

Use the [v5 rules](HOUSE_RULES.md) for paired comparisons. Checkpoints through #95 used v3 trump restrictions, and #96–261 used v4. Load the saved rules and observation version when resuming training. For evaluation, use the same rules for both teams.

Run `python -m tools.memory_test runs/Echo K` for a published checkpoint K. This diagnostic uses a separate seed and swaps sides on each of 1,024 paired deals. It reports outright wins, losses, timeouts and the win share with half credit for timeouts, plus a paired 95% confidence interval half-width.

Intermediate memory-model snapshots can store the exact FP16 policy used for evaluation to save disk. Initial, clean-stop and final weights and both rotating optimizer snapshots stay FP32. Always resume training from a verified optimizer snapshot.

To test individual parts of prior hands on the same deals, add `--hide packets` for both private transfers, `--hide tricks` for all plays, leaders and final winners, or `--hide bids` for bids and passes. These remove direct inputs only. Public outcomes such as the bidder and scores remain when hiding individual fields.

### Fourth bid above minimum

The fourth seat closes the auction. Count a jump when its bid exceeds the highest of the first three calls by more than 25. Divide by auctions in which the fourth seat took the contract, excluding passes. A jump adds no protection against another raise. Its price can still affect how the partner passes or how defenders play.

`python -m tools.fourth_bids` tests retained, trained Echo checkpoints missing from `runs/Echo/fourth-bids.json`. Add `--watch` to follow new checkpoints until the run ends or stops updating for 30 minutes. The watcher launches a separate GPU process per update. It leaves trainer data, model weights and optimization untouched. Restart the watcher after a trainer restart.

Each point uses 2,048 full games per mode under v5, including retrospective tests of earlier checkpoints. Both partnerships use that checkpoint. Play takes the top legal action and Sampled uses training-style randomness. Both use the same fixed deal sequences across checkpoints. Paired duplicates are verified and counted once. These are separate tests from the benchmark replays. Timeouts and −2,000 endings use the actual self-play counts since the preceding evaluation. The timeout axis uses a logarithmic scale with an offset of one per million to include zero.

### Echo model retention

Run `python -m tools.retain_echo` to preview the selection. Only use `--apply` after checking the list and preserving any additional checkpoints you need.

Retention keeps Echo Prime (#758), the top five available policies, the latest two, initialization, 102M, 300M, 400M, 500M, 590M and every 100M from 1B through 1.5B. Play and retention rank by mean outright win rate against Wild, Guide, Drift, frozen Echo 500M and frozen Echo 1B. The common-deal panel in `results/gpu/echo-1500m-league.csv` takes priority for each scored model. Published five-opponent rates fill gaps and break ties, followed by recency. Older runs without a complete panel use Echo 500M alone.

### Population continuation

At 80M each, the three branches played 16,128 fresh deal pairs per model at four mixed tables. Each table used three distinct guests for the whole match. The six assignments rotated evenly across dealers and candidate seats. Both seat orientations used the same deals across models. Percentages count timeouts as half a win.

| Other three seats | Starting Echo | Pure | Population | Shuffled |
|---|---:|---:|---:|---:|
| Student, Prime, Echo 1B | 51.65% | 52.69% | 52.89% | 51.67% |
| Echo #306, #596, #711 | 51.27% | 51.45% | 51.81% | 51.38% |
| Three new quantized Prime variants | 54.85% | 54.60% | 55.02% | 55.17% |
| Quantized #661, shuffled Prime, dropout Prime | 52.17% | 52.63% | 53.48% | 52.02% |
| **Overall** | **52.48%** | **52.84%** | **53.30%** | **52.56%** |

Population led Pure by 0.46 percentage points (approximate paired 95% interval −0.03 to +0.94) and the starting checkpoint by 0.82 points (+0.34 to +1.30). Uncertainty covers deal variation for four lineups and one training seed. Human play remains untested. A separate fresh check of the six fixed tests gave Population 50.25%, Pure 49.64% and Shuffled 49.05% on 4,096 paired deals per test.

At 82M, Population #19 played another 131,072 games with `tools.adaptation.SeatPanel` (trial 820019, 4,096 paired deals). The guest was either the held-out student or shuffle-06. Both opening assignments played both orientations as partner and opponent, with Prime filling two seats. Only Pop's prior-hand projection was zeroed in the control. The score, current hand and legal observations remained available. A changing guest redrew its policy each hand while retaining the seat's actual history.

| Gain from prior hands, percentage points | Fixed guest | Changing guest | Difference |
|---|---:|---:|---:|
| Partner | +1.62 | +1.28 | +0.34 |
| Opponent | +1.65 | +1.55 | +0.10 |

Averaging within deal before estimating uncertainty, earlier hands helped by 1.53 points (approximate 95% interval +1.08 to +1.98). The extra benefit with a consistent guest was 0.22 points (−0.34 to +0.78). The test establishes useful dependence on prior hands. It cannot identify what the model inferred from them, and zeroed memory can be unusual late in a match.

Start the three branches with `python -m tools.population --student FILE` from a completed #761 only. Pure mirrors the main Echo run from 1.5B without a second training run. Population and Shuffled start from the same full-precision weights and Adam state. The three models interleave batches of 8,000 on matching deals at the terminal learning rate and entropy coefficient.

Population and Shuffled alternate pure self-play with mixed batches. The live run used one guest through batch 413 (3.304M games per branch). From `guest_start` onward the shared batch seed draws one, two or three guests with equal probability on mixed batches. With two guests, they can be partners or opponents. Three guests leave a single learner. Seat assignments stay fixed through the match and rotate across tables for each opening dealer.

Each guest uses its own frozen partial Q1 or Q2 variant of the current branch. Mask fractions range from 7.2–20.1% for Q1 and 22.7–60.7% for Q2. Population keeps each mask for the match. Shuffled permutes recipes after each hand, allowing repeats. Each guest slot has a separate sequence for each table composition. Every four draws in that sequence use the same four recipes across branches at each hand depth, two of each precision. Tables in a batch share the draws. Actual exposure depends on game length. The CUDA sampler selects four learner decisions per hand and excludes every guest. Training logs record `guest_count` and opening `guest_recipes`.

The experiment compares the branches at 0, 2M and every 5M on matched, swapped deals. Main Echo keeps its 2M evaluations and also saves at each comparison so Pure always has matching weights. Six fixed tests cover Prime, frozen 1.5B, and two unseen policies as partners and rivals with Prime filling the spare seats. The saved student comes from the sequential distillation pilot. The other policy is shuffle-06. Variable head-to-head rivals are excluded from retention scores.

After a clean stop, clear the stop marker and use `python -m tools.population --resume`. The runner checks the last committed panels and training counters, restores the active optimizers and keeps the original 1.5B opponent. The final evaluation deals are reserved for the endpoint.

After a clean joint stop at 82M, `python -m tools.population --finish` freezes Shuffled as an evaluation opponent. Pure and Population continue together through the 100M evaluation. Pure then freezes at 1.6B total Echo games. Population continues alone to 250M, keeping the same guest schedule. The two frozen models remain in head-to-head evaluations and stay outside the six-test ranking. After another clean stop, `--resume` keeps the current stage.

The trainer rotates new weights automatically, preserving the best ten on the fixed experiment tests, 100M milestones, initial weights and latest two per branch. Pure maps to Echo checkpoints by batch. Echo also keeps its best ten by the five main benchmarks and every existing pre-run snapshot. The 1.5B optimizer lives in `runs/Echo/boundary-0761.npz`. The legacy standalone retention command targets earlier budgets. Use `runs/STOP-GPU` to request a clean stop for all three.

### Historical opponents

[Mix50 and Solo50](../plans/history50.json) started from Echo #761 and its optimizer under v5. We stopped both at 38.248M of 50M games. Both used the same deal seeds and unguided settings. On even batches, Mix50 faced frozen teams rotating through #306, #561, #661 and #711. Solo50 played itself throughout. Both learned from one partnership on those batches. Neither tested historical partners.

At checkpoint 8 on 16,384 fresh deal pairs, Mix50 won 50.99% against Solo50 (14.54% won both seats, 12.56% lost both). Across Prime, Echo 1B, #719 and #761, Mix50 led 51.37% to 50.59%. The paired difference was +0.78 percentage points (approximate 95% interval +0.46 to +1.10), averaging seats and opponents within each deal. One training seed limits generalization.

On matched self-play batches only (odd batches after differencing cumulative counts), −2,000 endings were 3.35% for Mix50 versus 6.03% for Solo50. Against Wild, Guide, Drift and Echo at 102M, 300M, 400M, 500M and 1B, average outright wins on the same 4,096 pairs used at 20M favored Prime (76.79%), then Solo50 (76.26%), #761 (75.81%) and Mix50 (75.74%). Guide and Echo 102M drove Mix50’s deficit. Keep Prime as the frozen control.

### Small student pilot

Generate fresh stochastic self-play with frozen teachers, keeping evaluation deals separate. Each teacher supplied 32,768 games with eight sampled decisions per hand. Students learned the legal action distribution and value over two passes per batch, decaying Adam from 0.001 to 0.00006. Prime taught two 1.16M students and one 2.91M student. Echo 590M taught two 1.16M students. Both sizes retained prior hands with 32 or 64 memory channels.

On 177,786 non-forced decisions from stochastic Prime games, the two small Prime students disagreed 23.0% of the time after distillation and 35.4% after 131,072 self-play games each. All five students lost ground against Prime at that point. Across those five frozen opponents, Prime won 61.10%, Solo50 60.58%, Mix50 60.51% and #761 60.40% on 2,048 shared deal pairs. Each paired 95% interval versus Prime included zero.

Students retained Adam state and shared one self-play deal stream at learning rate 0.00004 and entropy coefficient 0.012. A separate 131k check at 0.0000072 showed no recovery. Training Echo with these students remains untested.

We extended one Prime student per size to 5,005,312 games. On 8,192 fresh deal pairs against Prime, both teams chose their top moves. Changes show approximate paired 95% intervals in percentage points.

| Parameters | Distilled | 1.05M games | 5.01M games | Change from 1.05M |
|---|---:|---:|---:|---:|
| 1.16M | 42.12% | 31.13% | 33.41% | +2.28 ± 0.74 |
| 2.91M | 45.02% | 37.14% | 32.96% | −4.18 ± 0.76 |

On 4,096 separate pairs, the final students won 41.75% and 38.67% against their respective distilled originals. With both teams sampling moves against Prime, the smaller student returned near its starting win rate (25.32% to 25.84%) while the larger one declined (34.44% to 29.46%). One training run per size cannot isolate the effect of model size.

### Shorter distillation

Six Prime students (two sizes, three initializations each) shared teacher games. We stopped the same decay schedule at 8,192, 16,384, 24,576 and 32,768 games, then branched each snapshot into no self-play or 32,768 and 131,072 games with Adam retained or reset. Each of 120 checkpoints played Prime on the same 2,048 seat-swapped deal pairs.

| Self-play | Win vs. Prime | Repeatable difference | Identify from one game |
|---|---:|---:|---:|
| None | 40.92% | 0.93 pp | 35.55% |
| 32,768, keep Adam | 39.49% | 2.72 pp | 37.85% |
| 32,768, reset | 39.53% | 2.71 pp | 37.00% |
| 131,072, keep Adam | 36.49% | 3.98 pp | 39.62% |
| 131,072, reset | 36.84% | 4.64 pp | 41.26% |

Across 124,087 shared positions from Prime and Echo 590M, compare six rates when either action is legal. Measure bidding over partner or rival, sending trump or ace, and leading trump or ace. For each pair of seeds use the smaller absolute gap from two independent halves, counting reversals as zero. Average across traits, pairs, sizes and budgets.

For identification, estimate public bid and lead rates on half the deal pairs. Use a likelihood score on one unseen match at a time to distinguish three seeds within a setting (chance 33%). Both teammates used the same policy. The test measures whether styles can be recognized, not whether Echo learns them.

Start with 16,384–24,576 teacher games and 32,768 self-play games for variety. The 1.16M students at 8,192 teacher games and 131,072 self-play games became very passive. A 24-player shortlist used 30% minimum win and voluntary bid rates on the selection half, with eight distinct players per strength tier. Their held-out win rates against Prime ranged from 30.66% to 45.31%. These comparisons share training streams and one opponent.

### Longer self-play after 8,192 teacher games

All six students reproduced their 32,768 and 131,072 checkpoints before continuing with Adam. Win rates use the same Prime deals as above. Each size has three initializations sharing the same deals in training.

| Self-play games | 1.16M wins | 2.91M wins | 1.16M style gap | 2.91M style gap |
|---:|---:|---:|---:|---:|
| 0 | 34.13% | 36.60% | 1.12 pp | 1.87 pp |
| 32,768 | 32.13% | 35.89% | 2.39 pp | 2.86 pp |
| 131,072 | 24.98% | 32.85% | 5.17 pp | 4.08 pp |
| 262,144 | 20.53% | 29.28% | 5.25 pp | 3.23 pp |
| 524,288 | 21.88% | 26.34% | 5.43 pp | 5.86 pp |
| 1,048,576 | 22.28% | 26.64% | 6.82 pp | 5.22 pp |
| 1,572,864 | 21.82% | 27.18% | 5.15 pp | 5.80 pp |
| 2,007,040 | 22.64% | 28.12% | 3.13 pp | 3.91 pp |

Style gap uses the repeatable difference above. All six students ended below their 131k win rates. On one RTX 5090 the first 1,048,576 games averaged 44.8 s and 56.4 s per student respectively. Total training time averaged 83.7 s and 108.7 s through 2,007,040 games, with some evaluation running concurrently.

### Students at evaluation

Set `"students_per_eval": 2` in an unguided 64-hand CUDA graph plan with memory. The default is zero. Each regular panel, including initial and final evaluations, trains fresh 1.16M students from the current teacher on separate deals. A stop request skips generation. The students never enter the teacher's training or benchmark panel automatically.

Students share one batch of teacher games, fit the legal action distribution and value for four passes, then each play two independent batches with Adam retained. Distillation stops halfway through an eight-pass linear decay from 0.001 to 0.00006. The fast recipe uses the plan's table count and samples per hand. Two rotating directories hold evaluation weights under `runs/<name>/students/`. Read `latest.json` for the current files and `evals.jsonl` for elapsed times.

On a warmed RTX 5090 with 8,000 tables and four samples per hand, two runs each took 3.0 s for one student, 5.1–5.2 s for two, 7.3 s for three and 9.3–9.5 s for four. This includes saving weights and excludes playing the benchmark. Each student played 16,000 self-play games.

Ten students from four Prime batches won 30.42–33.54% on the same 2,048 pairs and bid voluntarily 34.37–50.63% of the time. The repeatable style gap was 4.56 pp overall and 3.76 pp within the four-student batch. A single game's public bids and leads identified the student 16.26% of the time (10% chance). An earlier two-pass recipe with faster decay won just 10.56% on average.

### Student round robin

Ten 16k students and four frozen opponents played all 91 matchups on the same 2,048 fresh deal pairs, both seats, one policy per team. Students averaged 82.9% wins against Wild, 86.1% against Guide, 84.0% against Drift and 31.4% against Prime. Peer averages ranged from 49.1% to 51.0%. The two highest averages differed by 0.02 pp (paired 95% interval −0.80 to +0.84).

The students came from four teacher batches (A, BC, DEF, GHIJ). On 4,096 new pairs, I beat Guide 2.82 ± 0.81 pp more often than A but beat Wild 0.88 ± 0.91 pp less often. The matchup swing was 3.70 ± 1.15 pp. Swapping only the trick policy into two reference teams (B and E) favored I over D by 1.95 ± 0.63 pp. D's initial auction advantage with F and I as references fell to 0.09 ± 0.78 pp. Intervals are approximate 95% across matched deals.

Replaying all ten training seeds reproduced their weights. The repeatable style gap before and after self-play rose from 3.46 to 4.56 pp, mostly in passing and leads. Three training seeds from A's identical distilled weights and optimizer produced ace-lead rates of 64.0%, 66.4% and 53.5% at 16k when both options were legal. Substituting only the leads against the original yielded 49.99%, 50.42% and 49.67% on 4,096 fresh pairs. The ordering changed by 256k. At 1.024M the full policies scored 36.1–41.5% against the original on 2,048 pairs. This tests one starting policy. No adaptation by Echo was measured.

### Distillation by size and game count

The sweep used 39 settings with three seeds each. Each seed shared the same Prime deals and shuffles across sizes. The nine initializations were reused across settings. Widths 64, 144 and 384 with 2, 8 and 32 history channels gave 99,152, 302,400 and 1,162,512 parameters. All used full history. The 144-wide network needs hidden-layer initialization even though its width matches the output dimension.

Each block sampled four decisions per hand from 8,000 fresh games. The students fit Prime's legal action probabilities and value in shuffled batches of 4,096 with Adam at `0.001 / (1 + updates / 130)`. Each block received all its passes before the next block. No student self-play. Each checkpoint played both seats on the same 2,048 held-out pairs against Prime. The sweep varies feedback volume, capacity and history width. Three training seeds give limited precision.

| Teacher games × passes | 99k wins | 302k wins | 1.16M wins |
|---|---:|---:|---:|
| 8k × 1 | 2.82% | 5.35% | 10.55% |
| 8k × 2 | 5.52% | 10.95% | 18.44% |
| 8k × 4 | 10.09% | 18.84% | 28.24% |
| 8k × 8 | 15.45% | 26.23% | 32.23% |
| 32k × 1 | 10.13% | 21.58% | 29.22% |
| 32k × 2 | 15.70% | 26.64% | 32.85% |
| 32k × 4 | 21.16% | 29.26% | 35.82% |
| 64k × 1 | 16.04% | 26.52% | 32.90% |
| 64k × 2 | 21.04% | 29.77% | 36.18% |
| 64k × 4 | 24.92% | 31.31% | 38.46% |
| 128k × 1 | 21.48% | 29.70% | 36.39% |
| 128k × 2 | 25.37% | 31.07% | 38.38% |
| 128k × 4 | 27.53% | 32.99% | 39.97% |

At 128k × 4, the three students of each size unanimously chose the same alternative to Prime on 21.85%, 18.02% and 13.49% of the shared positions respectively. These alternatives may be equally good. Repeatable style gaps were 0.97, 0.62 and 0.64 pp, close to within-player variation of 0.58, 0.63 and 0.70 pp. The smaller students often shared the same tendencies. For example, at 99k the three led an ace 69.9–72.1% of the time when another lead was available, versus 62.0% for Prime.

With similar update counts, 128k × 1 beat 32k × 4 by 0.33, 0.44 and 0.57 pp in the three size averages. These differences varied across seeds. On another 2,048 fresh pairs, the 128k × 4 students averaged 78.6%, 84.0% and 90.2% wins against Wild, 83.5%, 87.6% and 91.0% against Guide, and 80.9%, 85.6% and 91.2% against Drift.

### Opening signals

Echo Prime #758, v5, first hand at 0–0. The auction, exchange and meld play out naturally. With **no trump ace in any meld**, how often did the bidder hold both trump aces before the lead?

| Trump lead | Top move | Sampled moves |
|---|---:|---:|
| Ace | 21,447 / 33,242 (64.5%) | 13,713 / 22,232 (61.7%) |
| Ten | 14,655 / 14,656 (99.99%) | 9,078 / 10,894 (83.3%) |
| King | 3 / 165 (1.8%) | 858 / 5,058 (17.0%) |

These are validation counts on 393,216 fresh deals per policy. Sampling applies to every seat from the auction onward. The frequencies describe this lineup and opening situation. A specific observer also knows their cards, the auction, other meld and possibly the exchange.

On the original 98,304 deals, 30,398 bidders held both trump aces and at least one trump ten. Force the ace or ten, then play greedily. Both leads take ten points from the bidder and win. All three replies have identical legal options across the two runs. The first changed reply came from the next defender on 4,137 deals, the partner on 4,635 and the last defender on 2,061. At least one changed on 35.6%. Later replies can also react to earlier changes. When both aces were public, 11 of 126 deals had changed replies. That small subgroup also differs in hand composition.

Leading the ten drew 0.79 more points from defenders and 0.37 fewer from the partner on trick one. Net hand margin improved on 9.36% of deals and fell on 9.18%. The average change was −0.03 ± 0.93 points. Forcing ten then ace versus ace then ten gave −0.50 ± 0.72. Where Prime naturally chose either lead (24,733 deals), its choice averaged −0.43 ± 0.71 versus always leading the ace and −0.08 ± 0.55 versus always leading the ten. No clear advantage. These are total effects including subsequent decisions by the bidder. They do not establish intent or belief.

With both aces, both tens and a king (8,802 deals), forcing the king instead of the ace changed replies on 72.7%. Prime never naturally chose that king. It carries five points. Cashing both cards in opposite orders gave +0.04 ± 1.98 for king first. Replacing only the defenders after the exchange with students A, F, H or I changed how often the first defender reacted to ten versus ace (6.2–13.4% versus Prime's 13.6%). Neither these swaps nor swapping only the partner yielded a clear average margin advantage for the ten.

```powershell
$model = 'runs/Echo/model-0758.npz'
python -m tools.lead_probe $model
python -m tools.lead_probe $model --king
python -m tools.lead_probe $model --natural greedy --start 12 --batches 48
python -m tools.lead_probe $model --natural sampled --start 12 --batches 48
```

Use `--partner FILE` or `--defenders FILE` to change trick policies after the exchange. Estimates are [mean, approximate 95% half-width] across deals. Margin is the bidding team's score change minus the defenders' change, including sets and meld.

### Does earlier play help against a consistent player?

`python -m tools.adaptation CANDIDATE ANCHOR STUDENT1 STUDENT2 --trial 0` uses unguided v5 models. One seat plays the candidate, one a student, two the anchor. Redraws choose between the two students each hand, retaining that seat's history. Only the candidate loses prior hands in the memory control. The score and current hand remain visible.

Prime as both candidate and anchor, with students F/I and A/H on trials 0 and 1 respectively. Average complementary student assignments and both seat orientations per deal, counting timeouts as half. Results combine 16,384 deal pairs. Values are percentage point gains from keeping memory.

| Student seat | Fixed | Redrawn | Fixed minus redrawn |
|---|---:|---:|---:|
| Partner | +1.15 ± 0.37 | +0.92 ± 0.37 | +0.23 ± 0.35 |
| Opponent | +1.19 ± 0.38 | +1.64 ± 0.38 | −0.45 ± 0.35 |

Memory can help interpret scores or change which later hands occur. In a separate check, replay hand six with the same five-hand prefix, score and cards. Cross keeping or switching the student with keeping or hiding the candidate's memory. Across deals surviving all prefixes, the extra memory benefit when the student stayed was −0.50 ± 1.14 net points for partners (15,795 pairs) and +0.50 ± 1.16 for opponents (15,798). A separate linear classifier using the candidate's visible five-hand history distinguished the two students on held-out deals with 70–72% accuracy for partners and 65% for opponents. Recognizable behavior alone did not establish profitable adaptation.

On the fixed panel with full history, Mix50 minus Solo50 at checkpoint 8 was +0.39 ± 0.37 pp with a student partner and −0.21 ± 0.36 pp with a student opponent. Both used one training seed. Intervals cover deal variation only.

## Player diversity

### Rolling population pilot

Prime #758 was frozen throughout. We screened 150 candidates from 14 methods. Each played 1,024 deal pairs with a copy of itself against Prime and another 1,024 pairs partnered with Prime against Prime. Each pair swaps teams on the same sequence of deals, with half credit for timeouts. Across candidates each role uses the same deals. The screen totals 614,400 matches.

| Method | Players | vs Prime | With Prime | Changed moves | Style gap | Build per player |
|---|---:|---:|---:|---:|---:|---:|
| Checkpoint blend | 10 | 50.3% | 49.6% | 15.1% | 1.5 pp | 1.1 ms |
| Extrapolation | 10 | 47.7% | 49.2% | 10.9% | 1.0 pp | 1.0 ms |
| Layer mixes | 10 | 45.3% | 46.1% | 14.1% | 2.6 pp | 1.1 ms |
| Checkpoint differences | 10 | 45.8% | 48.4% | 18.9% | 3.0 pp | 4.5 ms |
| Dropout | 10 | 48.2% | 49.5% | 12.7% | 2.7 pp | 1.0 ms |
| Shuffled connections | 10 | 45.5% | 47.6% | 20.5% | 5.0 pp | 1.2 ms |
| Low rank | 10 | 49.6% | 49.8% | 12.0% | 2.1 pp | 1.6 ms |
| Partial Q1 | 10 | 38.6% | 44.7% | 30.7% | 4.6 pp | 1.4 ms |
| Partial Q2 | 10 | 41.5% | 45.8% | 33.1% | 5.0 pp | 1.9 ms |
| Single teacher | 12 | 32.2% | 39.9% | 40.3% | 4.1 pp | 1.59 s |
| Two successive teachers | 12 | 37.6% | 43.6% | 37.5% | 3.4 pp | 3.25 s |
| Student as teacher | 12 | 28.4% | 38.1% | 42.4% | 4.4 pp | 3.83 s |
| Solo training | 12 | 30.3% | 39.5% | 41.3% | 5.2 pp | 3.13 s |
| Three-player leagues | 12 | 30.2% | 39.5% | 41.7% | 5.1 pp | 3.90 s |

Changed moves compare greedy choices with Prime on 87,919 non-forced decisions sampled from two independent blocks of stochastic Prime play. Style gap averages within-method pairwise differences across eight frequencies. Count the smaller absolute gap if the direction repeats across blocks, zero otherwise. The frequencies cover raising against rivals or partner, opening above minimum, sending trump or aces, leading trump or aces, and playing a counter while an opponent leads the trick. Card frequencies require both choices to be legal. This last metric includes winning plays. These statistics screen behavior only.

The 384-wide students started in groups of three from #758, #511, #661 or #306. Each used 8,192 teacher games and four passes. Sequential students continued distillation with the next teacher in cyclic order, doubling exposure. A matched one-teacher run at twice the budget would be needed to isolate the teacher effect. Recursive students used width 144 and one student teacher per group. Solo and league branches restarted from identical frozen student weights with fresh Adam, learning from one team for four batches of 8,192 matches at 0.00004. League opponents alternated between the two other students frozen before each batch. Leagues minus solo scored −0.10 ± 0.51 pp. Within a teacher group, style gaps were 1.29 pp after distillation, 3.11 pp after solo training and 4.36 pp after league play.

Build times are warmed GPU medians for mutations with parents resident. Student times are approximate wall times per cohort divided by three, including initial distillation and some concurrent GPU activity. All use FP16 for evaluation. At 8,192 seats the isolated forward pass with history already projected took 0.393 ms for Prime, 0.154 ms for width 384 and 0.141 ms for width 144.

#### Does the player change which move pays?

On fresh first hands at 0–0, Prime made the first three bids. Keep deals where an opponent held the bid and Prime ranked pass and the minimum raise as the top two legal actions within one bounded logit. Force each action and continue greedily. Change only the partner or only the current high bidder after the auction. Measure the fourth bidder's team margin for raising minus passing, including sets and meld. The seat substitution isolates play after the bid. In real games someone else might have bid differently.

On 57,344 such deals, raising against the high bidder earned +21.0 ± 4.7 points with Prime, +6.4 ± 4.7 with Q2-07 and −7.9 ± 4.7 with sequential-03. The latter two scored 38.35% and 37.40% against Prime on 8,192 new pairs each. The paired payoff gap was 14.25 ± 2.18 points. These players were selected after exploration.

On a separate 28,672 deals, six new Q2 masks at the same setting and six other sequential students gave +2.94 ± 6.43 and −6.96 ± 6.47. The gap was **9.91 ± 1.84 points**. They scored 36.74% and 37.02% on matching fresh 1,024-pair screens. As partners the same groups gave +18.49 and +15.66. The original shuffle-06 versus Q1-04 gap of +11.19 flipped to −1.97 on fresh variants. Screen individual players before reuse. Intervals are approximate 95% over deals after averaging variants, conditional on the tested players. These hand margins establish neither match wins from adaptation nor inference of a player's identity.

To recreate the direct variants, load unguided v5 policies with `tools.adaptation.load` and call `tools.offspring.variant(base, history, family, index, generation=0)`. Use #758 as base and [306, 511, 596, 661, 711] in order as history. The screen used settings 0–9 per family with `tools.offspring.screen(base, candidates, stream('offspring/v1/screen'))`, where candidates yields (name, policy) pairs. The refresh used generations 1–6 at shuffle 6, Q1 4 and Q2 7. Keep a generated policy fixed through each match.

### Sparse noise

Run `python -m tools.perturb 306 .cache/sparse-306` followed by `python -m tools.perturb_report .cache/sparse-306`. The first command reuses completed pairings in that folder. For an independent rerun with the same seeds use a fresh folder. Report inputs are the per-match counts and two probes. The CSV contains one row per player, opponent and 512-deal block. Divide counts by the corresponding opportunities, contracts, hands or games. A jump skips the smallest legal raise. The two partnerships share each game, so count games and hands only once.

The 590M policy was frozen at the start. Each seed picked 1,024 positions in each of the three hidden weight matrices, 512 in the 60 action columns and 512 in the history projection. Within a seed the same Gaussian draws were scaled by 0.75 or 3 times each matrix's standard deviation over eligible columns. Rounding to FP16 changed 4,093–4,096 weights. No biases changed. The tournament used greedy choices in full games. Separate probes compared greedy actions on identical positions sampled from stochastic Echo play with the actor's actual prior hands.

Mild and strong variants changed 6.1% and 16.9% of non-forced decisions. They won 51.2% and 48.6% of tournament games on average. Unmodified Echo won 51.2%. A2 raised more frequently and made fewer contracts. D2 led fewer aces with similar bidding. Both shifts repeated across halves. Five noise directions give exploratory evidence for style variation. No variant demonstrated an advantage over Echo.

For scale, each partnership below played the **same opponent**, frozen Echo 590M, on the tournament’s 1,024 deal sequences with sides swapped. The first three rows use the published benchmark settings from `plans/echo.json`. Raise rates exclude the opener and forced passes. Opening leads cover hands in which that partnership won the auction. Differences in which hands they bid on affect these rates.

| Partnership | Optional raise | Ace on first lead | Aces sent per packet | Win rate |
| --- | ---: | ---: | ---: | ---: |
| Wild | 32.9% | 39.5% | 0.67 | 5.1% |
| Guide | 5.1% | 79.3% | 1.58 | 5.9% |
| Drift | 13.4% | 75.4% | 1.94 | 4.9% |
| Echo | 46.4% | 72.1% | 1.45 | 50.0% |
| A2 | 52.7% | 65.1% | 1.46 | 46.9% |
| D2 | 46.1% | 63.5% | 1.44 | 48.8% |

### Random low-precision opponents

Echo 878M players use frozen checkpoint 450. Five seeds select individual weights across all matrices including history. Each mask stays fixed across games. The 10%, 25% and 50% masks are nested within a seed. Q1 uses the sign and mean absolute magnitude per block of 32 inputs per output. Q2 assigns four equally spaced levels between each block’s minimum and maximum. Unselected values and biases stay FP16. These are behavioral tests with FP16 inference.

Each variant partnership faced unmodified Echo on the same 1,024 deal sequences in both seat orders, 133,120 games total. Score gives half credit at timeout. Each player's 95% interval measures uncertainty across deal pairs. For comparisons, average the five seeds per deal before calculating paired differences. This measures deal uncertainty for those five masks. Mixed partnerships and learning effects remain untested.

| Fixed change | Score vs Echo | Changed moves | Close | Clear | Disagree with peers |
|---|---:|---:|---:|---:|---:|
| Sparse noise, 4,096 weights | 46.37% | 19.14% | 35.71% | 5.25% | 28.50% |
| Column noise matched to Q2 10% | 49.12% | 20.54% | 42.35% | 1.72% | 27.96% |
| Q2 10% | 48.94% | 19.47% | 41.40% | 1.17% | 24.81% |
| Q2 25% | 47.36% | 27.00% | 48.33% | 3.83% | 29.78% |
| Q2 50% | 43.55% | 34.24% | 53.24% | 8.88% | 29.99% |
| Q1 10% | 45.02% | 26.66% | 45.58% | 6.41% | 33.73% |
| Q1 25% | 35.31% | 38.19% | 54.44% | 15.70% | 41.69% |
| Q1 50% | 17.51% | 48.62% | 61.36% | 29.46% | 47.81% |

Close and clear decisions correspond to the bottom and top quartiles of the gap between the two highest action scores in each phase. Peer disagreement compares masks at the same precision.

In 797 matched auctions, changing only the opening bid from 250 to 275 changed Echo’s unordered four-card pass 37 times. Each Q2 10% variant changed 30–46 passes. This measures sensitivity to that one bid change.

## Reproducing benchmarks

Use a retained checkpoint and a fresh output directory. The browser benchmark requires Zig 0.13 and a browser with Float16Array, Math.f16round and WebAssembly SIMD support.

```powershell
New-Item -ItemType Directory -Force .cache | Out-Null
& $py -m tools.quantize 758 .cache/quant-758
& $py -m tools.quantize 758 .cache/quant-758 --probe
foreach ($mode in 'games','probe','signal','report') {
    & $py -m tools.random_bits 758 .cache/random-bits-758 $mode
}
zig cc -target wasm32-freestanding -msimd128 -nostdlib -O3 '-Wl,--no-entry' '-Wl,--export-memory' -o .cache/matvec.wasm tools/browser/matvec.c
& $py -B -m tools.browser_bench 758
& $py -B -m tools.browser_bench 758 --serve
```

## Profiling

The live worker records a `profile` in each training row. The wall times `rollout_ms` and `learn_ms` cover full games and subsequent reward preparation, shuffling and updates. The logs also include throughput, padded rows, row utilization, rounds, history allocation depth and update count. `pool_mib` measures CuPy's process-wide allocation pool, including cached blocks shared across modes. Use separate processes to compare memory use.

```powershell
(Get-Content runs/Echo/train.jsonl -Tail 1 | ConvertFrom-Json).profile
& $py -m tools.benchmark_matches runs/Echo 758 8000 --modes split native both --repeat 6
```

Use an idle GPU for isolated measurements. The benchmark resets weights and Adam moments before each batch and uses the configured starting rates. Discard iteration zero. The harness retries batches that need additional graph captures. It reports synchronized wall time and CUDA event intervals. `small_seconds` is part of play for rounds below a quarter of the starting tables. `history_gather` is part of update. The benchmark excludes evaluation and disk writes.

### RTX 5090

On an 8,000-game batch, issuing the same gameplay kernels individually versus replaying the existing CUDA hand graph took 658 vs. 421 ms for Prime and 431 vs. 138 ms for the 99k student. These are medians of three warmed runs per path on one fixed seed per model, with identical results, observations and sampled action records. The two models played different numbers of hands. These times exclude learning.

A separate local prototype captured the fixed 4,096-row dense distillation update with a dedicated cuBLAS handle and a device learning rate. Shuffling, variable-length history, partial batches and teacher labeling stayed outside this graph. The ordinary loop and prototype both used hand graphs. Generating a student on 32k games × 4 averaged 8.51 vs. 4.69 s at 99k, 8.58 vs. 4.76 s at 302k and 8.44 vs. 4.73 s at 1.16M. Two warmed runs per size included teacher games, learning and saving. Full-precision weights and Adam moments matched exactly. The prototype is experimental and the regular trainer still uses the ordinary update loop.

The table sweep used four warmed batches per size with the optimized path. Rates divide the total games or hands by elapsed seconds. The last column measures how many rows in captured graphs contained live games.

| Tables | Games/s | Hands/s | Active rows |
|---:|---:|---:|---:|
| 4,000 | 8,979 | 104,590 | 88.1% |
| 8,000 | 11,377 | 132,535 | 92.8% |
| 12,000 | 12,007 | 139,906 | 94.5% |
| 16,000 | 12,823 | 149,246 | 95.7% |

Echo keeps 8,000 games per policy refresh and the existing optimizer minibatches. A 16,000-table batch was about 13% faster in this sweep but doubles the games played before refreshing the policy. Throughput alone cannot establish which learns faster.
