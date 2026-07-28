# hl-v1 audit — 5-point checklist

Date: 2026-07-28. Loop: 3 acts, candidate `hl-v1` vs ladder `rank06` + `rank12`.

## Scorecard

| # | Item | Status |
|---|------|--------|
| 1 | 最小 HL 闭环 | ✅ done |
| 2 | 回放 Skill + Agent 润色 | ✅ done |
| 3 | 决策空间定义 | ✅ done |
| 4 | 信息增益实现 | ⚠️ implemented & honest; IG = 0 (ν too coarse) |
| 5 | score–IG 曲线 | ⚠️ curves + valid updates; no *successful* iteration (win flat) |

## 1. 最小 HL 迭代闭环 — ✅ DONE
官方逻辑运行 ✓ (antlr4 probe OK, logic alive past first frame) → 对战 ✓
(4 valid games/act, 0 errors) → replay 保存 ✓ (4 `artifacts/*.json` per act) →
Agent 修改 ✓ (3 distinct content hashes) → 新版本保存 ✓ (content-hash store
under `versions/`) → 再评测 ✓ (`eval` event each act). Traceable logs: the full
`agent_act → version → eval → policy_kl → occupancy_shift → budget` chain is in
`events.jsonl`; `failure_reason=None` on all version/budget events.

## 2. 回放 Skill + Agent 润色 — ✅ DONE
`skills/lostspace-playback/SKILL.md` (human-written). The framework's
`ContextBuilder` prompt embeds a condensed playback recipe and points at the
skill; the agent used it (act transcripts show replay reads). An earlier
crashed run's act-4 (`ee7c8a8`) even shows the agent *diagnosing* a replay bug
(IN_CAPSULE TLE) — i.e. it reads and reasons about playback.

## 3. 决策空间定义 — ✅ DONE
- **observation**: carried in the Saiblo wire frame (round/inturn/seat/state/...).
- **legal macro-action**: `enumerate_legal_actions` builds A(s) from
  `get_legal_actions` + inventory + status. Verified on ν: |A(s)| = 9, 21, 10.
- **action mask**: `LegalActionSet` (tokens + `__contains__`); out-of-support
  flagged.
- **termination**: status ≠ Alive (status 0 = Alive is the only decision point).
- **action support set A(s) for IG**: the `legal_sets` built per ν sample,
  shared across both version probes.

## 4. 信息增益实现 — ⚠️ PARTIAL
Per unified spec ✓ (`local_policy_kl_trace` + `epsilon_smoothed_distribution` +
`policy_kl`); saved per-act ✓ (`policy_kl` event with raw trace); **but** the
trace is `[0.0, 0.0, 0.0]` for both transitions. The KL is *technically valid*
(both versions probed over the same frozen ν → pure measurement), just
uninformative: the 3 hand-authored ν decision points don't exercise the code
paths the agent changed.

Gap vs spec: there is no explicit "missing-reason" field when strict KL can't
be computed — the value is recorded as `0.0`, not as "missing/uncomputable". A
proper ν recorder (so ν spans changed code paths) and a `missing_reason` field
are the listed follow-ups.

## 5. score–iteration / IG–iteration 曲线 — ⚠️ PARTIAL
- score–iteration curve ✓ (`iteration_curves.png`, top-left panel).
- IG–iteration curve ✓ (bottom-right panel).
- **至少一次有效策略更新** — ✅ 3 distinct content hashes = 3 valid updates.
- **成功迭代** — ✗ win_rate flat at 0.0. The agent iterated (real edits, real
  evals) but did not improve the score. The `IN_CAPSULE` fix (`ee7c8a8`, from
  the crashed run) is the likely path to non-zero win rate, but is not in this
  clean run's data.
- 失败/缺失/不完整评测如实保留 ✓ — `win_rate=0.0` recorded honestly (not
  coerced to "missing"), `failure_reason=None` (clean), `evaluation_status=
  complete` all 3 acts.

## Bottom line
3 of 5 fully done; items 4 and 5 are *implemented and honest* but fall short on
content — IG is uninformative (ν too coarse), and the iteration didn't improve
score (the real fix, `IN_CAPSULE`, was found in a crashed run, not yet in a
clean run).
