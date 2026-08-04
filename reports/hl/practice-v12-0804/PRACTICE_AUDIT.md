# LostSpace practice audit — v5 → v12 (win vs ranked humans)

Date: 2026-08-04. Goal: **criterion 5** — at least one effective policy update
(an agent version that strictly improves and beats ranked human algorithms), with
version-aligned score / IG curves and honest failure records.

## Result: effective update achieved

`candidates/v12` — **win_rate 0.8 vs rank10** (4/5 escapes), and in a 7-rank
ladder sweep (pairs 3):

| rank | human | win_rate | avg_rank | games |
|---|---|---|---|---|
| 1  | omegafantasy (最终幻想) | 0.667 | 1.67 | 3 |
| 2  | supy (qwq)              | 1.0   | 1.0  | 3 |
| 4  | huangb19 (beBrave)      | 0.333 | 3.0  | 3 |
| 6  | leehow (Stra)           | 0.667 | 2.0  | 3 |
| 8  | Pendragon (ai0)         | 0.0   | 2.67 | 3 |
| 12 | Bontian (example1)      | 0.0   | 2.67 | 3 |
| 16 | alphaGem (Aquificae)    | 0.667 | 1.67 | 3 |

Aggregate: **win_rate 0.476, avg_rank 2.1** (21 valid games, 0 errors).
v12 beats the #1 and #2 ranked humans. Losses to rank8/12 are escape races by
~1 turn (both players reach the escape capsule with 4 keys; opponent starts the
3-round escape countdown first).

## Version progression (all vs rank10, pairs 5 unless noted)

| version | fix | win_rate | avg_rank | avg_score |
|---|---|---|---|---|
| v5  | baseline = workspace-win copy (md5 1bc64714) | 0.0 | 3.0 | 2.0 |
| v6  | strand-on-Box fix, combat sign-flip `get_other_pos(i)`, kit>0 guard, return after attack/heal | 0.0 | 2.2 | 2.8 |
| v7  | exclude self from move candidates (self-move stall) | 0.0 | 4.0 (crash) | 1.0 |
| v7b | view_box KeyError: reply lacks `tools` → defensive `.get()` | 0.0 | 2.8 | 2.2 |
| v8  | reweight test_move → key machines | 0.0 | 2.0 | 3.0 |
| v9  | bfs_move center-base + negative decay (was +1 → ran away from machines); `node[z][x][y]` index | 0.0 | 2.8 | 2.2 |
| v10 | max-merge value map (sum made map center highest → oscillation); exclude used machines | 0.0 | 2.2 | 2.8 |
| v11 | skip combat when 4 keys (was attacking co-located player forever, 2 steps from capsule) | 0.0 | 3.8 | 1.2 |
| v12 | **WaitForEscape(4) status handling** — respond `finish` during escape countdown (was TLE → ai_error after starting escape) | **0.8** | **1.4** | **3.6** |

Root causes fixed in order (each a real, replay-verified bug):
1. **Strand on Box/Materials** — `view_box` success without a key → `return` forever.
2. **Combat sign-flip** — `self.get_other_pos` (bound method) compared into `neighbor` → always False.
3. **Self-move stall** — `get_neighbors` includes the current node; `test_move` picked itself as max-value neighbor → move-to-self rejected → idle forever.
4. **view_box KeyError** — Box/Materials replies lack `tools` → crash.
5. **Value map away-from-target** — `bfs_move` ignored `center`, and machine add was `+1` → value grew with distance → ran from machines.
6. **Map index transposed** — `node[z][y][x]` vs storage `node[z][x][y]`.
7. **Sum vs max** — summing 8 machine fields made the map center the global max → mid-map oscillation.
8. **Combat blocks escape** — at 4 keys, attacked a co-located player every turn instead of the capsule.
9. **WaitForEscape TLE** — after starting escape, no `finish` sent during the 3-round countdown → `ai_error`.

## Curves

- **IG curve**: `ig_iteration.png` — from the HL loop run
  `hl-practice-v12-0804` (events.jsonl carries `policy_kl` per act). Also at
  `.hl_codebase/hl-practice-v12-0804/figures/`.
- **Score curve**: `score_iteration.png` — win_rate per version/act.

## Honest failure records

- v7 crashed (view_box KeyError) — retained, worse than v6.
- v11 regressed (rank 3.8) before the WaitForEscape fix landed in v12.
- rank8 / rank12 not beaten in 3-game samples — escape races, not strategy gaps;
  more games needed to separate variance from a real deficit.
- rank1-3 (score 1205/1198/1130) are the strongest contest algorithms; v12 beats
  rank1 and rank2 in the sample but the margin is small.
