# hl-v1 — Claude Code session transcripts

Each HL "act" spawns the real `claude` CLI headless to edit `agent.py`. Claude
writes a full transcript (every tool call + model turn) to:

```
C:\Users\27364\.claude\projects\<cwd-slug>\<session_id>.jsonl
```

The `session_id` is an opaque UUID claude generates — you cannot read it from
the filename. **Locate a session by matching mtime to the eval's `created`
timestamp**, not by the UUID text.

## Folder (cwd-slug)

The HL loop runs claude with cwd `…\AgentBenchFramework\.hl_codebase\hl-v1\workspace`.
Claude slugifies that (non-alphanumeric → `-`) to:

```
C:\Users\27364\.claude\projects\E--HL-Agent-AgentBenchFramework--hl-codebase-hl-v1-workspace\
```

All hl-v1 act sessions live here.

## This loop's 3 acts

| act | eval `created` (UTC) | session_id | transcript |
|----:|----------------------|------------|------------|
| 1 | 2026-07-28T17:24:12Z | `c56b54d5-cbc8-45d1-897a-925a3b7f117a` | `…\workspace\c56b54d5-….jsonl` |
| 2 | 2026-07-28T17:29:34Z | `6844e8cf-4ebf-467e-b579-0c766a8946ce` | `…\workspace\6844e8cf-….jsonl` |
| 3 | 2026-07-28T17:39:22Z | `3e76048d-3c91-4bea-a257-b8002e07a660` | `…\workspace\3e76048d-….jsonl` |

Open the latest act's transcript:
```bash
ls -t ~/.claude/projects/E--HL-Agent-AgentBenchFramework--hl-codebase-hl-v1-workspace/*.jsonl | head -1
```

## Other sessions in the same folder (NOT this loop)

The folder also holds two earlier loops — do not confuse them with the 3 acts
above:

- **Jul 27 crashed debugging run** (produced framework commit `ee7c8a8`,
  the IN_CAPSULE fix): `1c0b78e2`, `92366883`, `cc323fc3`, `9d98fdc7`,
  `c7fa6e3e`, `0efec189` (act0004 = the IN_CAPSULE act).
- **Jul 29 ~00:44–01:08 dry attempt** (superseded by the committed loop):
  `fafb46c8`, `c7d5ab82`, `ee68f42d`.

## Durable fix (landed)

The harness now captures claude's `session_id` and resolves the transcript
path, writing both into the `version` event (framework commit `262c6ba`,
branch `liuzhuo/lostspace`). **Every future run's `events.jsonl` self-documents
its claude history** — no mtime guessing. The 3 acts above predate that fix, so
their mapping here is reconstructed from mtimes.
