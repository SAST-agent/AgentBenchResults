# workspace-win — first verified wins (2026-08-02)

Hand-rebuilt candidate agent (BFS + REAL_EDGES navigation). Fixes vs the seed /
deepseek workspace agent:

- BFS navigation over `REAL_EDGES` mined from `mapconf2.map` (110 nodes), replacing
  the value-field that stalled at the elevator (same-cell self-pick) and the
  hardcoded candidate map (~135/147 wrong tiles).
- Defensive parse of the Materials interact reply (server returns no `tools`).
- Attack only on real `attack`-mask targets in real neighbor tiles + 4-round
  break-off (no stale-pos empty-attack loops).
- `WaitForEsacape` (status 4) sends `finish` so the 3-round timer ticks (was TLE→Error).

## Verified matches

| run | vs | result |
|-----|----|--------|
| `20260802_1522_c57b1140` | rank10 | **2/3 first-place wins** (`escaped=True`, score `{'0':4}`), 1 early death |
| `workspace-realedges` | rank10 | REAL_EDGES navigation validation |
| `workspace-vs6` | rank6 | 2/3 escapes (2nd place, opponent escapes faster) |

Aggregate `win_rate 0.667` vs rank10 — the first time any version collects all
4 keys and escapes. Full diagnosis: `AgentBenchFramework/HL_DEBUG_REPORT.md` §8.
