# Pinochle training lab

Four players, two partnerships and a 2,000-point target. Each model learns bidding, trump selection, private four-card exchanges and trick play through full-game GPU self-play.

[Dashboard](http://127.0.0.1:10005/) · [House rules](docs/HOUSE_RULES.md) · [GPU setup](docs/GPU.md) · [Profiling](docs/GPU.md#profiling) · [Research](docs/RESEARCH.md)

## Play

[Online deployment](online/README.md) runs Play and FP16 inference on Cloudflare independently of the local lab.

[Play](http://127.0.0.1:10005/play)

Play requires local Echo weights, `config.json` and `evals.jsonl` in `runs/Echo/`. These files are excluded from Git. On a fresh installation, [train Echo without frozen opponents](docs/GPU.md#echo). The small timed models below are for training experiments only.

Play solo, watch self-play or create a room. Share the code, link or QR code. The host can choose a different model for each open seat. Each bot plays on the CPU and keeps its checkpoint for the match.

Choose **Bot model** and **Checkpoint**. Best, Latest and Previous resolve when the match starts. Pick a numbered snapshot to lock in a version. Echo ranks against Wild, Guide, Drift, Echo 500M and Echo 1B, using the [1.5B comparison](results/gpu/echo-1500m-league.csv) where available. Echo Prime is #758. Pop and Shuffled rank against six fixed tests, with equal weight for Prime, Echo 1.5B, and the Student and shuffled opponents as both partners and rivals. Pop keeps the top ten, the latest two and every 100M milestone.

In solo play, **Undo** returns to your last decision, including any bot moves since then. A four-card exchange counts as one decision. Undo works across hands and reopens a finished match until you leave or start another game.

Turn on **☆ Echo hints** beside the turn heading, even between hands. Hints follow the model assigned to your seat. Stars mark its suggested cards or trump. Gold marks your selections. Hints start off in each browser and appear only when you have a choice. When sharing a screen, reveal your hand first.

After the four-card exchange, **Meld** shows each player’s scoring cards and points. Everyone playing taps **Continue** before the first lead. Replays show the same step automatically.

The final scorecard plots both teams after every hand. **Save image** downloads a PNG. **Copy link** includes the team names, winner and scores in the link itself, so it works on the home network after the room closes. It contains no cards or room access keys.

Use the same browser and address to rejoin. Leaving gives your seat to its bot and transfers hosting to another seated player if available. Rooms survive restarts and expire after six hours of inactivity. An active game keeps local links to its weights until the room closes, expires or returns to the lobby.

### Query completed games

Play stores local results in `runs/play-10005/play.sqlite3`. Open it read-only for analysis. The `games`, `hands` and `moves` tables include names, final scores, meld, exchanges, cards and bids. A null `echo_checkpoint` means a human made the move. For bots, use `player` and `echo_checkpoint` together since different models can share a number. Seat numbers 0–3 are North, East, South and West. Teams 0 and 1 are North/South and East/West. Moves 1–4 are bids, 5 names trump, 6–13 exchange cards and 14–61 play the tricks. Card IDs use clubs, diamonds, hearts and spades in blocks of six, ordered 9, J, Q, K, 10, A.

This query compares fourth-seat bids by player, excluding passes.

```sql
SELECT player, echo_checkpoint, count(*) AS bids,
       round(100.0 * avg(jumped), 2) AS jump_pct,
       round(100.0 * avg(made), 2) AS made_pct
FROM fourth_bids
GROUP BY player, echo_checkpoint
ORDER BY bids DESC;
```

Only the local `rooms` table holds recovery data, including hashed device identifiers. The completed-game tables contain no room codes or device credentials. The web service exposes no SQL endpoint.

## Training

**Net sweeps** subtracts the percentage of deal pairs lost on both sides from the percentage won on both sides. Zero is even. Expand **Seat swaps** for all four outcomes. **Win after loss** counts the share of losses whose reverse game was won. Both metrics exclude pairs with a timeout.

**Mixed-table win rate** rotates Pop, Echo Prime, the frozen Student and Echo 500M through all 24 seat orders on 512 deal sequences. Each decisive game gives both partners a win, so the four rates average 50%. Run `python -m tools.mixed --watch` alongside Pop for retained and upcoming checkpoints. The trend averages the last five recorded evaluations.

[Echo](plans/echo.json) completed 1.5 billion games of full-match self-play. Its final evaluation included Wild, Guide, Drift, frozen Echo 500M, frozen Echo 1B and the previous checkpoint.

**Experiments** appears during a live comparison and disappears when it ends. [Experiment notes](docs/GPU.md#historical-opponents) stay in the repo. Training runs, model weights, optimizer saves and Play data stay local under `runs/` and are excluded from Git.

From the repository root in PowerShell, use the [setup instructions](docs/GPU.md#setup-and-operation) once. Start the dashboard and rooms independently of the trainer.

```powershell
.\start-gpu.ps1 -DashboardOnly
```

The launcher defaults to loopback. See [LAN settings](docs/GPU.md#local-network) for shared rooms. To train one model without existing checkpoints, run

```powershell
.\start-gpu.ps1 -Name trial01 -Model 3M -Hours 1
```

The dashboard shows the latest named group. Select a metric and an evaluation, then **Watch replay** to see the opening auction and all four hands. Training logs, weights, evaluations and replays stay local under `runs/`.

## Verification

```powershell
$py = '.venv\Scripts\python.exe'
& $py -m unittest -q
& $py -m tools.report_gpu --matches-only
node tests/test_dashboard.mjs
node tests/test_replay.cjs
```

| Directory | Contents |
|---|---|
| [docs](docs/) | Rules, training protocol and research |
| [plans](plans/) | Full-game experiment configurations |
| [web](web/) | Dashboard and replay player |
| [tools](tools/) | Benchmarks, audits and result export |
| [tests](tests/) | Simulator, trainer, dashboard and replay checks |
| [results](results/gpu/) | Shared checkpoint ranking data |
