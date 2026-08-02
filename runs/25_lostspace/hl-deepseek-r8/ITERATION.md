# hl-deepseek-r8 — 5-act HL iteration (2026-08-02)

Raw DeepSeek coding-API loop, 5 acts vs ladder `rank10`, curriculum
rank10→rank8→rank6→rank4→rank2→rank1, early-stop rule (KL<0.05 after act 5).
This run is the measurement-vs-win diagnosis run: **the pipeline measured a
real policy update, but the agent never won.**

## Outcome

| act | edit | win_rate | policy_kl ig | note |
|-----|------|----------|--------------|------|
| 1 | initial | 0.0 | — | seed |
| 2 | parametrize | 0.0 | **0.927** | first real IG across 6 runs |
| 3–5 | parametrize | 0.0 | 0.0 | no first-action flip / out-of-support |

`win_rate` flat 0.0 — deepseek's rewrites never collect keys nor escape. The
KL loop rewards "flip the first action at a fabricated reference state"
(`nu-v2-t3`), structurally disconnected from game validity. See
`reports/hl/hl-deepseek-r8/AUDIT.md` and the framework `HL_DEBUG_REPORT.md`.

Follow-up: the workspace agent was hand-rebuilt to win (`workspace-win`). The
next HL act's target: adopt the BFS + REAL_EDGES navigation from that agent.
