# hl-deepseek-r8 audit — 5-point checklist

Date: 2026-08-02. Loop: 5 acts, candidate `hl-deepseek-r8` vs ladder `rank10`
(raw DeepSeek API, not claude CLI). See `HL_DEBUG_REPORT.md` (framework) for the
full diagnosis chain.

## Scorecard

| # | Item | Status |
|---|------|--------|
| 1 | 最小 HL 闭环 | ✅ done |
| 2 | 回放 Skill + Agent 润色 | ✅ done (R2 validated) |
| 3 | 决策空间定义 | ✅ done (`decision_space.py`) |
| 4 | 信息增益实现 | ✅ done — act2 `ig=0.927` (first real KL>0 across 6 runs) |
| 5 | score–IG 曲线 | ✅ done — curve rendered; win flat at 0.0 (see §5) |

## Events (5 acts)

`agent_act → version → eval → policy_kl → budget` chain in `events.jsonl`:

| act | edit_type | win_rate | policy_kl ig | n_ok | note |
|-----|-----------|----------|--------------|------|------|
| 1 | initial | 0.0 | — | — | seed copy |
| 2 | parametrize | 0.0 | **0.927** | 5 | first-act flip → real IG |
| 3 | parametrize | 0.0 | 0.0 | 8 | no first-action flip |
| 4 | parametrize | 0.0 | 0.0 | 8 | same |
| 5 | parametrize | 0.0 | 0.0 | 8 | same |

## 4. 信息增益 — ✅ DONE (measured honest)

`policy_kl.ig` = ok-only `kl_mean` over the reference set (nu-v2-t3, 8 legacy +
11 multi-props samples). Act 1 has no IG point (no prior version) — correct.
Acts 3–5 `ig=0.0` are honest: the reference set ν (frozen on the prior policy)
does not cover the new first-action, so those points are recorded as missing /
out-of-support, never imputed.

## 5. score–IG 曲线 — ✅ done, win flat (honest)

`ig_iteration.png` (KL/IG per iteration) + `score_iteration.png` (win_rate per
iteration). Win rate is flat 0.0 across all 5 acts: deepseek's rewrites flip the
first action but never improve play — the measurement rewards "flip the first
action at a fabricated reference state", structurally disconnected from winning.

## 6. Follow-up (2026-08-02) — win path opened outside the HL loop

After r8, the workspace agent was hand-rebuilt (`HL_DEBUG_REPORT.md` §8):
BFS navigation over REAL_EDGES mined from `mapconf2.map`, fixing the seed's
same-cell stall, the ~135-wrong-tile hardcoded map, a Materials `tools`
KeyError crash, stale-pos attack loops, and the `WaitForEsacape` finish gap.

Real matches vs `rank10` → **2/3 first-place wins** (`escaped=True`,
score `{'0':4}`, `win_rate 0.667`; see `runs/25_lostspace/workspace-win/`).
The HL loop's own agents still never win — that is the honest signal this
report keeps visible.

*附: key files*
- events stream: `events.jsonl` (this dir)
- curves: `ig_iteration.png`, `score_iteration.png` (reproducible from
  `plot_curves.py`, pure reader of the events stream)
- versions: `versions/<content_hash>/agent.py` (5 snapshots)
- winning matches: `runs/25_lostspace/workspace-win|workspace-realedges|workspace-vs6/`
