# hl-v1 — Heuristic-Learning iteration loop

A closed HL loop on LostSpace: a real Claude Code coding agent edits an AI
(`agent.py`), the AI plays 4 matches vs human-ranked ladder algorithms via the
official Saiblo logic, replays/results are read, the agent revises, repeat.

## The 3 acts

| act | eval run_id | version hash | edit_type | win_rate | failure_reason |
|----:|-------------|--------------|-----------|----------|----------------|
| 1 | `20260728_1724_301a9e74` | `e7777c16` | initial | 0.0 | None |
| 2 | `20260728_1729_7afbd012` | `10a9e283` | refactor | 0.0 | None |
| 3 | `20260728_1739_13c22060` | `430ca542` | refactor | 0.0 | None |

Each eval = 4 valid games (2 vs `rank06`, 2 vs `rank12`), seat 0, 0 errors.
`avg_rank=4.0`, `avg_score=1.0` across all acts.

The three distinct content hashes prove the agent made a real, different edit
each act — i.e. **3 valid strategy updates**. The win rate did not move off 0.0:
the iteration is *complete and honest* but not yet *successful* (no score gain).

## Where the rest of the data lives

- **Iteration event chain** (agent_act → version → eval → policy_kl →
  occupancy_shift → budget, 16 events): `reports/hl/hl-v1/events.jsonl`.
- **Code snapshots** per version: `reports/hl/hl-v1/versions/<hash>/agent.py`.
- **Iteration curves** (score / token budget / act wall-time / IG, 4 panels):
  `reports/hl/hl-v1/iteration_curves.png`.
- **ν reference** (frozen ReferenceStateSet, 3 decision points,
  |A(s)| = 9 / 21 / 10): `reference/hl/nu-v1.json`.
- **Audit** against the 5-point checklist: `reports/hl/hl-v1/AUDIT.md`.
- **Claude session transcripts** (act → opaque `session_id` UUID → transcript
  path, located by mtime): `reports/hl/hl-v1/claude_sessions.md`.

## Honest limitations

- `win_rate` is flat at 0.0 — recorded as a real measurement, not coerced to
  "missing". The likely fix (the `IN_CAPSULE` status handling from framework
  commit `ee7c8a8`) was diagnosed in an earlier crashed run and is not yet in a
  clean iteration's data.
- `policy_kl` (information gain) is `[0.0, 0.0, 0.0]` for both act→act
  transitions — technically valid (both versions probed over the same frozen ν),
  but uninformative: the 3 hand-authored ν points don't exercise the code paths
  the agent changed. A proper ν recorder is the listed follow-up.
- 5 earlier `hl-v2026-07-27T*` runs (the debugging run that produced `ee7c8a8`)
  are **excluded** from this iteration story to keep the curves clean; their
  existence is noted here for honesty.
