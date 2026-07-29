# AgentBenchResults

Runs are stored under `runs/{game}/{agent}/{run_id}/`.  `summary.json` is the
authoritative aggregate snapshot and `events.jsonl` is the first-hand event
stream.  The GitHub Pages workflow validates the report pipeline, aggregates the
registry, and publishes visualizations.

In addition to legacy Elo and win-rate fields, the report supports:

- `benchmark_score`, `raw_score`, `evo_score`, and `gain`;
- learning/evaluation/total budget ledgers and named AUC axes;
- strict trajectory-KL traces with incomplete episodes preserved as gaps;
- benchmark version, train/validation/test population, and per-case results.

For 24_miracle, the only accepted frozen benchmark version is
`24m-frozen-v1`. A run marked `complete` is accepted only when the frozen
population is exact and all 72 unique case identities are present with complete
status and a terminal `win`, `loss`, or `draw` result. These Miracle-specific
rules are selected from the registry game identity and are not applied to other
games' benchmark fields. Trajectory KL is recomputed from each decision's full legal action IDs
and raw new/old distributions using `epsilon=0.01`, `KL(new || old)`, and a
new-policy rollout. Uploaded trace totals and local-KL scalars are display
inputs only and are not trusted as the metric source; when present, they must
agree with the recomputed values. A complete evaluation must contain a nonempty
set of KL events, and every such event must be strictly valid and complete.
Every KL event, including incomplete and failed measurements, carries a unique
positive integer episode identity in strictly increasing event-stream order.

Each Miracle research run carries a canonical `research_manifest.json` beside
`summary.json`. The summary references the official protocol version,
benchmark version, and SHA-256 of the exact manifest bytes. CI strictly reads
UTF-8 JSON, verifies the byte hash, validates the complete 72-case identity and
seed bundles, and compares each result's seeds with its manifest case. It does
not regenerate Framework seeds.

An overall `complete` is accepted only when the manifest explicitly reports
`AUTHORITATIVE_READY`, `authoritative_ready=true`, all rank02/rank10/rank16
audits qualified, and no blockers. In addition, the exact canonical manifest
digest must be independently registered in the version-controlled
`APPROVED_MIRACLE_MANIFESTS` allowlist for its benchmark version. A digest
carried by a run or referenced by that run's summary cannot approve itself.
The production allowlist is currently empty, so production CI rejects every
24_miracle run that claims `evaluation_status=complete`.

Approval is deliberately separate from run submission. First, the real
old/new-policy binding and Judge seed integration must be implemented and
reviewed, and rank02, rank10, and rank16 must all qualify. Framework can then
generate a new canonical `AUTHORITATIVE_READY` manifest. A human reviewer must
audit the relevant source, asset hashes, randomness controls, and exact
manifest bytes. Only a separate Results code/configuration change may register
the reviewed digest. Ordinary run data must never modify the allowlist. Results
CI permits `complete` only after that independent registration and all other
case, seed, and KL checks pass.

Missing, internally blocked, or independently unapproved randomness evidence
is shown as blocked or unapproved and cannot be converted to ready or zero.
The repository's current real Framework manifest remains
`BLOCKED_NOT_AUTHORITATIVE` and is known for display only; it is not approved.
Tests inject an isolated, fake-only future-qualified digest solely to exercise
the success path, and that digest is absent from the production allowlist.

Decision-change rate is not part of the current research contract.  Missing
metrics remain missing and are never converted to zero by the report.
