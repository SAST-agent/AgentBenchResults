---
name: lostspace-playback
description: Read and extract information from LostSpace game playback (replay) artifacts — the JSON replay files, matches.jsonl, and summary.json produced by each eval run. Use this whenever you need to answer "what happened in this match?", "who won and why?", "what did player X do?", or compare runs across a cand-* agent's history.
---

# LostSpace Playback Reader

Each LostSpace eval run writes a **playback bundle** under
`runs/25_lostspace/<agent>/<run_id>/`. This skill tells you how to read it fast
without reading 20 KB of raw JSON by hand.

## 1. What's in a run directory

```
<run_id>/
├── run.toml                 # metadata: who, when, config
├── summary.json             # metrics: win_rate, h2h, lostspace aggregate
├── matches.jsonl            # one line per match (the headline result)
├── events.jsonl             # the same match result + an "episode" event
└── artifacts/
    └── <opponent>-pair000-seat0.json   # THE REPLAY (frame-by-frame)
```

**Read order for a quick answer:** `matches.jsonl` → `summary.json` →
`artifacts/*.json` only if you need the turn-by-turn story.

## 2. The headline — `matches.jsonl`

One JSON object per line. This is usually all you need:

```json
{
  "candidate_rank": 1,            // 1=first ... 4=last (candidate's finishing rank)
  "candidate_result": "win",      // "win" | "loss"
  "candidate_score": 4,           // rank points: 4=1st, 3=2nd, 2=3rd, 1=4th
  "candidate_seat": 0,            // which seat the candidate played (0..3)
  "end_info": {"0":4,"1":3,"2":1,"3":2},  // final rank points per seat
  "opponent": "rank6_leehow",
  "pair": 0,
  "ranking": [0,1,3,2],           // seat order, best→worst (seat 0 won here)
  "replay": "artifacts/rank6_leehow-pair000-seat0.json",
  "seconds": 14.985,              // wall time
  "turns": 1346,                  // total rounds played (≤100 rounds × ~4 turns)
  "winner": 0                     // seat that won
}
```

**Decode the result at a glance:**
- `candidate_score` 4 → won (1st); 3 → 2nd; 2 → 3rd; 1 → 4th.
- `ranking` lists seats best→worst; `winner` is the winning seat.
- `end_info` maps seat→rank-points. To find *which player* finished where,
  remember **the candidate is always at `candidate_seat`** (here seat 0).

## 3. Aggregate across the agent's runs — `summary.json`

Skip the boilerplate; jump to the `lostspace` block:

```json
"lostspace": {
  "aggregate": { "wins":1,"losses":0,"win_rate":1.0,"avg_rank":1.0,
                 "avg_score":4.0,"avg_turns":1346.0 },
  "by_opponent": { "rank6_leehow": { ...same shape... } },
  "by_seat":     { "0": { ...same shape... } }
}
```

`by_opponent` and `by_seat` let you slice the record — e.g. "how does cand-v4
do vs each opponent" or "from each starting seat". `h2h` at the top level gives
the same as a head-to-head win-rate map.

`avg_score` ≥ 3.5 ≈ consistently top-2; `avg_turns` low means fast games
(quick escape), high means the agent stalled.

## 4. The replay file — frame-by-frame

This is where the "why" lives. The artifact is a **JSON array**:

```
[
  birthplaces,    # index 0 — 4 spawn coords, one per player
  round_1,        # index 1 — actions for round 1
  ...
  round_N,        # up to 100 rounds
  score_dic       # last index — {"0":4,"1":3,...} (same as end_info)
]
```

So `len(replay) == 2 + number_of_rounds` (typically **102** for a full game).

### Coordinates are shifted by −3

The grid is `0..6`; the replay centres it on `-3..3`. To convert a replay coord
to grid coord: `grid = replay + 3`. Layer `z`: `0`=top, `1`=middle, `2`=bottom.

Default spawns (player → replay coord → grid coord):

| player | replay | grid |
|--------|--------|------|
| 0 | `[-3,-3,1]` | `[0,0,1]` |
| 1 | `[ 3,-3,1]` | `[6,0,1]` |
| 2 | `[ 3, 3,1]` | `[6,6,1]` |
| 3 | `[-3, 3,1]` | `[0,6,1]` |

So **player 0 starts NW, player 1 NE, player 2 SE, player 3 SW** (in grid
terms). The escape capsule is at the center, grid `[3,3,0]` = replay `[0,0,0]`.

### Each `round_i` = 4 turns

`round_i` is a list of **4 turns**, one per player in seat order `0..3`. Each
turn is a **list of action dicts** recorded that turn (empty list `[]` = the
player skipped / was dead / had already escaped). So:

```python
replay[1]            # round 1
replay[1][0]         # player 0's actions in round 1 (a list)
replay[1][0][0]      # player 0's first action dict in round 1
```

### Action types (the `type` field)

| type | meaning | key fields |
|------|---------|-----------|
| `move` / `flink` | moved (flink = fast-move) | `pos` |
| `attack` | attacked an enemy | `attack` = `[startpos, endpos]` |
| `died` | player died | optional `box` (drop pos) |
| `regenerate` | respawned | `pos` |
| `escaped` | **won** (escaped via capsule) | — |
| `escape_capsule` | started/aborted escape countdown | `to_escape` bool |
| `getkey` | picked up a key | `keyid` (list) |
| `keymachine` | opened a key machine (corner) | `pos` |
| `place_trap` | laid LandMine / Sticky | `trap_type`, `pos` |
| `detect` | probed a tile | `tar_pos` |
| `inspect` | inspected media | `pos`, `interprops` |
| `hp_update` / `cure` / `kit` / `use_kit` | hp change | `hp` |
| `tool_update` | inventory changed | `tools` |
| `map_update` | map event (not a player action) | `args` = `[kind, ...]` |
| `ai_error` | the AI crashed / misbehaved that turn | `error_log` |

`map_update` kinds: `box_disappear`, `door`, `trap_trigger`, `trap_destroy`.

## 5. Game rules you need to interpret a replay

LostSpace is a **4-player free-for-all** on a 7×7×3 grid. To win you must:

1. **Collect 4 keys** — one from each of the 4 corner KeyMachines
   (grid corners `[0,0]`, `[6,0]`, `[6,6]`, `[0,6]`, all on layer 1; replay
   `[-3,-3,1]`, `[3,-3,1]`, `[3,3,1]`, `[-3,3,1]`).
2. **Escape** via the capsule at the center (grid `[3,3,0]` = replay `[0,0,0]`).
   Entering the capsule starts a countdown (`escape_capsule` with
   `to_escape:true`); `escaped` fires when the countdown completes.

**Ranking = escape order, then survivors by score.** First to escape = rank 1
(score 4). If nobody escapes, ranked by keys collected / survival.

So a winning agent's replay shows roughly: a burst of `keymachine`+`getkey`
events (one per corner), a `move` path converging on `[0,0,0]`, then
`escape_capsule` → `escaped`. In the cand-v4 wins, this all happens within
~35 rounds.

## 6. Quick extraction recipes (Python)

These run with plain stdlib — no framework needed.

### Who won and the final standings
```python
import json
r = json.load(open("artifacts/...json", encoding="utf-8"))
scores = r[-1]                 # {"0":4,"1":3,"2":1,"3":2}
ranking = sorted(scores, key=lambda s: -scores[s])   # ['0','1','3','2']
print("winner:", ranking[0], "standings:", ranking)
```

### A player's key events (the storyline)
```python
KEY = {"getkey","keymachine","escape_capsule","escaped","place_trap",
       "attack","died","regenerate","ai_error"}
for ri, rnd in enumerate(r[1:-1], start=1):       # skip birthplaces & score_dic
    for act in rnd[player]:
        if isinstance(act, dict) and act.get("type") in KEY:
            print(f"r{ri} p{player}:", act)
```

### A player's path (positions over time)
```python
for ri, rnd in enumerate(r[1:-1], start=1):
    pos = None
    for act in rnd[player]:
        if isinstance(act, dict) and act.get("type") in ("move","flink","regenerate"):
            pos = act["pos"]
    if pos: print(f"r{ri}: grid={[c+3 for c in pos]} (replay {pos})")
```

### Count action types (anomaly scan)
```python
from collections import Counter
c = Counter()
for rnd in r[1:-1]:
    for turn in rnd:
        for act in turn:
            if isinstance(act, dict): c[act.get("type")] += 1
print(c)
```

### Compare all of an agent's runs at once
```python
import glob, json
for m in glob.glob("runs/25_lostspace/cand-v4/*/matches.jsonl"):
    d = json.loads(open(m, encoding="utf-8").read())
    print(d["run_id"] if "run_id" in d else m,
          d["candidate_result"], "rank", d["candidate_rank"],
          "turns", d["turns"])
```
(`matches.jsonl` doesn't include `run_id` — the directory name is the run id.)

## 7. Reading `ai_error` correctly

`ai_error` with `error_log: "runError"` means that AI returned a malformed /
non-action response that round and the judger substituted a no-op (per the
saiblo-faithful TLE rule). It is **expected** for several ranked human
algorithms — they rely on the judger's TLE to keep the game moving. Do **not**
treat a high `ai_error` count as a bug in *your* agent unless it's on your
candidate's seat. In the cand-v4 replays, the noise comes from the filler
opponents (seats 2 and 3), not the candidate.

A typical anomaly scan: `Counter` of `ai_error` per `playerid`. If seat 0 (your
candidate) has many, investigate; otherwise it's background noise.

## 8. Cheat sheet — answer common questions fast

| Question | Look at | Field |
|----------|---------|-------|
| Did the candidate win? | `matches.jsonl` | `candidate_result` / `candidate_score` |
| Final standings? | `matches.jsonl` or `r[-1]` | `ranking` / `end_info` |
| How many games won overall? | `summary.json` | `lostspace.aggregate.win_rate` |
| vs a specific opponent? | `summary.json` | `lostspace.by_opponent.<name>` |
| From each seat? | `summary.json` | `lostspace.by_seat` |
| Why did they lose? | replay `KEY` events for the winner vs candidate | who got keys / escaped first |
| Did the candidate stall? | replay `move` count for seat 0 + `ai_error` count | low moves / high errors on seat 0 |
| Where did the candidate go? | replay `move` `pos` for seat 0 | add 3 for grid coords |
| Quick anomaly scan | `Counter` of action `type` | unexpected `died`/`attack`/`ai_error` |

## 9. One-command text view (if the framework is on PYTHONPATH)

```bash
cd AgentBenchFramework && PYTHONPATH=src
python -m agentbench_frame.lostspace.replay_view path/to/replay.json
python -m agentbench_frame.lostspace.replay_view replay.json --round 12 --player 0
```

This renders a human-readable turn log so you don't parse JSON by hand. Prefer
it when you only need to *read* one game; use the Python recipes above when you
need to *summarize or compare* many games.
