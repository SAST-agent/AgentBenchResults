# hl-deepseek-r8 — iteration transcripts

Each HL "act" calls the raw DeepSeek coding API (not the claude CLI) to edit
`agent.py` inside the per-run workspace. Full act transcripts are NOT part of
this submission — they are ephemeral debug data under the framework's
gitignored `.hl_codebase/hl-deepseek-r8/transcripts/`.

The reproducible artifacts here are:
- `events.jsonl` — the full research stream (every `agent_act` / `version` /
  `eval` / `policy_kl` / `budget` event, with timestamps and content hashes).
- `versions/<content_hash>/agent.py` — one snapshot per version, content-hashed.

## Where to find the live workspace agent

The final hand-rebuilt winning agent (BFS + REAL_EDGES navigation) lives at
`AgentBenchFramework/.hl_codebase/hl-deepseek-r8/workspace/agent.py`
(gitignored, not in this repo). Its verified matches are committed here under
`runs/25_lostspace/workspace-win/` and `workspace-realedges/`.
