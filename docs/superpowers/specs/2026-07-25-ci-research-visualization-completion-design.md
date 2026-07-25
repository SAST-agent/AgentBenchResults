# CI Research Visualization Completion Design

## Status

Validated with the project owner on 2026-07-25.

## Goal

Complete the CI report visualizations that can be derived from the framework's
current first-hand evidence, without changing the framework schema. The report
must let a researcher inspect performance, policy change, learning cost, and
runtime cost across an iteration, while preserving missing data and provenance.

The main performance quantity remains benchmark score: the pass/win rate on a
fixed evaluation set. Trajectory policy KL remains the primary information
change measurement and is never combined with occupancy shift.

## Non-goals

- Do not add confidence intervals, significance tests, thresholds, or levels.
  The current event stream does not define independent repeated-trial groups
  reliably enough to infer them.
- Do not add or alter framework event schemas.
- Do not infer RL/HL type, opponent identity, player side, or experimental
  grouping from names.
- Do not interpolate missing measurements.
- Do not treat occupancy shift as KL or add it to KL.
- Do not introduce a frontend framework or a build dependency. Continue using
  generated static HTML, Jinja templates, and Chart.js.

## Source-of-truth and compatibility

1. `events.jsonl` is the preferred first-hand source for time-series evidence.
2. `summary.json` remains the derived run snapshot and the fallback for legacy
   fields.
3. Unknown future event types remain readable and are ignored by current
   derivations.
4. New report-side fields are additive. Existing result repositories and old
   runs must still render with explicit empty states.
5. Malformed, non-finite, incomplete, or internally inconsistent events are
   excluded from scientific curves and counted in quality diagnostics.
6. Missing points remain gaps. The report must not forward-fill, interpolate,
   or silently substitute a different axis.
7. JSON embedded in HTML must continue to use the existing safe serializer.

## Information architecture

### Overview dashboard

The dashboard stays compact and supports cross-run orientation:

- latest benchmark score, gain, learning-only acts, and run completeness;
- performance curve with a selectable x-axis;
- raw/evolved/gain series when explicitly available;
- episode trajectory KL;
- AUC and learning-only budget cards;
- quality/evidence summaries;
- run ledger linking to exact run details.

The overview is not a decision-level debugger. Detailed traces live on a run
page.

### Agent and game pages

Existing game and agent pages remain comparison ledgers. Agent score charts gain
the same explicit axis semantics when data exists, but do not synthesize points
from summary-only runs. Run rows link to exact run details instead of only the
agent aggregate page.

### Run detail page

Add a stable generated route:

`/<game>/<agent>/runs/<run_id>/index.html`

The page presents one experiment's evidence:

1. Performance panel with axis selector:
   `coding-agent act`, `rollout episode`, `environment step`, `token`, and
   `wall time`.
2. Score series:
   `evolved/score`, `raw`, and `gain`, only where each value is explicitly
   reported. A summary-level raw score may be shown as a labelled horizontal
   reference, but must not be converted into fabricated point observations.
3. Episode trajectory KL curve:
   x = episode, y = `trajectory_kl_episode` in `nats / episode`.
4. Decision KL explorer:
   x = decision index within the selected episode, y = local policy KL in
   `nats / decision`.
5. Decision evidence inspector:
   legal action IDs, selected action, old/reference distribution, new/active
   distribution, context, support metadata, and recorded errors.
6. Occupancy shift curve in its own auxiliary panel.
7. Coding-agent usage:
   prompt/completion/total tokens, elapsed time, and tool calls versus
   coding-agent act.
8. Runtime resource curves:
   CPU, RSS, optional GPU utilization, and optional GPU memory versus wall
   time.
9. Benchmark-case outcomes, run metadata, quality diagnostics, and source
   evidence counts.

## Required curves

### Performance and efficiency

- benchmark score/pass rate vs coding-agent act;
- benchmark score/pass rate vs rollout episode count;
- benchmark score/pass rate vs environment step;
- benchmark score/pass rate vs token consumption;
- benchmark score/pass rate vs wall time;
- raw, evolved, and gain over the selected explicit axis;
- token consumption vs coding-agent act;
- elapsed time vs coding-agent act;
- tool-call count vs coding-agent act;
- CPU and memory vs wall time;
- GPU utilization and GPU memory vs wall time when reported.

### Information change

- trajectory KL per episode;
- local policy KL per decision for a selected episode;
- old/reference and new/active action distributions for a selected decision;
- occupancy shift per episode as a separate auxiliary curve.

No confidence band is drawn in this phase.

## Derivation model

### Score points

Preserve all supported axes on each valid score event:

- `coding_agent_act`
- `episode`
- `env_step`
- `token`
- `time_s`

Also preserve explicit `score`, `raw`, `evo`, and `gain` values. For rendering:

- `score` is the canonical evolved benchmark value;
- `evo` may alias `score` only when the event contract explicitly identifies
  them as the same field;
- `gain` may be derived as `evo - raw` only when both values are present in the
  same observation;
- absent values stay absent.

A selected axis includes only points with a finite value for that axis and a
finite selected y-value. Points are ordered by x with stable event order as a
tie-breaker.

### Trajectory KL episodes

Continue deriving episode KL from validated `policy_kl_trace` first-hand
decisions. Preserve, rather than discard:

- episode identifier and status;
- trajectory KL sum;
- mean local KL;
- decision count;
- estimand;
- opponent name;
- seed;
- player ID/side;
- support and context metadata;
- validated decision records.

Incomplete episodes appear in evidence tables but not as a primary scalar point.

### Decision KL

Each valid decision keeps:

- within-episode decision index;
- local KL;
- chosen action ID;
- legal action IDs;
- old/reference probabilities;
- new/active probabilities;
- optional context and error fields.

Distribution bars align by the recorded legal action IDs. The report must not
reorder one distribution independently of the other or invent unreported
actions.

### Filters

Run-detail filters are populated only from explicit fields:

- episode;
- opponent;
- player side/ID;
- episode status.

The controls filter already-derived evidence in the browser. Missing metadata is
shown as `unknown`, not guessed. Filtering never changes the source arrays.

### Coding-agent usage

From valid `coding_agent_act` events, preserve:

- act ID;
- provider and status;
- policy version before/after;
- tool-call count;
- prompt, completion, and total tokens;
- token accuracy;
- elapsed time;
- start/finish times;
- raw output reference and error metadata.

The primary x-axis is the coding-agent act ID. Cumulative token and elapsed-time
series may be shown only when individual events represent incremental costs;
otherwise points are labelled as per-act values.

### Resource samples

Preserve timestamp/wall-time and supported resource fields:

- `cpu_percent`, accepting legacy `cpu_pct` as an alias;
- `rss_mb`;
- `vms_mb`;
- `gpu_util`;
- `gpu_mem_mb`.

No zero value is substituted for an absent resource. CPU, memory, and GPU use
separate axes or separate panels where units differ materially.

### RL and HL comparison

Cross-run comparison may group or filter using the explicit run `type`. Both RL
and HL share the same KL units because the framework receives policy
distributions over the same finite action support; HL supplies one-hot
distributions. The CI must not infer type from the agent name.

## Chart behavior

- Use line/scatter charts with `spanGaps: false`.
- Axis selector labels include units and affect only the intended chart.
- Legends identify run and metric unambiguously.
- Tooltips show exact values and available provenance.
- Charts have table or textual evidence directly below them where scientific
  inspection benefits from exact values.
- Empty states explain whether evidence is absent, malformed, incomplete, or
  unsupported by a legacy run.
- Responsive layouts may stack panels but must retain axis labels and table
  access.
- Reduced-motion preferences remain respected.

## Builder changes

`scripts/report_builder.py` will:

1. retain rich score, policy-KL, usage, occupancy, and resource event fields;
2. derive chart-ready series without mutating first-hand records;
3. create per-run detail payloads;
4. generate the new run-detail route;
5. update overview, game, and agent run links;
6. keep old `data.json` consumers working through additive keys;
7. extend `assets/charts.js` with reusable multi-series, bar, selector, and
   filter helpers.

`scripts/templates/run.html` will own run-level progressive disclosure.
Existing templates will remain readable when every new collection is empty.

## Testing and acceptance

Builder tests must cover:

- all five score axes and raw/evo/gain preservation;
- no fabricated points when axes or values are absent;
- decision KL and distribution alignment;
- incomplete/malformed trajectory evidence exclusion;
- explicit opponent/player/status filter values;
- coding-agent usage derivation;
- resource alias handling and missing GPU values;
- stable, escaped run-detail routes and links;
- legacy summary-only runs;
- generated HTML containing the expected chart payloads and no `NaN`/Infinity;
- gaps remaining gaps.

Acceptance requires the complete test suite to pass and a generated fixture site
to be inspected for overview, agent, game, compare, and run-detail pages at
desktop and narrow widths.
