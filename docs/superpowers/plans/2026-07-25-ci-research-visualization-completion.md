# CI Research Visualization Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render every scientifically valid performance, trajectory-KL, decision-KL, occupancy, coding-agent usage, and runtime-resource curve supported by current AgentBench first-hand evidence.

**Architecture:** Extend `derive_research()` with additive, validated chart-ready records while preserving raw event semantics. Keep the overview compact, add one generated static run-detail page per run, and put reusable Chart.js axis switching and filtering in `assets/charts.js`. No framework schema or frontend dependency changes are required.

**Tech Stack:** Python 3 standard library, Jinja2, MarkupSafe, static HTML/CSS, Chart.js 4.4, `unittest`.

## Global Constraints

- `events.jsonl` remains the preferred first-hand source and `summary.json` remains the legacy fallback.
- Do not add or alter framework event schemas.
- Do not add confidence intervals, significance tests, thresholds, or levels.
- Missing values remain gaps; never forward-fill, interpolate, or substitute another axis.
- Occupancy shift remains separate from policy KL.
- RL/HL grouping uses only explicit run `type`.
- Continue using generated static HTML, Jinja templates, and Chart.js; add no frontend dependency.
- All embedded JSON must remain safely escaped and finite.
- Local `main` is never merged; work only in the existing `worktree/ci-report` worktree.

---

## File structure

- Modify `scripts/report_builder.py`: validate and preserve rich evidence, derive dashboard/run payloads, emit run routes, and extend shared chart JavaScript.
- Modify `scripts/templates/base.html`: add reusable form/filter/detail styles and navigation state.
- Modify `scripts/templates/index.html`: add the overview score-axis selector and exact run links.
- Modify `scripts/templates/game.html`: link each ledger row to its exact run page.
- Modify `scripts/templates/agent.html`: add exact run links and preserve per-run comparison.
- Create `scripts/templates/run.html`: own run-specific performance, KL, distribution, occupancy, usage, resource, and evidence views.
- Modify `tests/test_report_builder.py`: add fixture events and behavior/HTML assertions for all new derivations.
- Create `tests/fixtures/research-report/registry.toml`: register one rich visualization fixture run.
- Create `tests/fixtures/research-report/runs/arena/rl-v1/run-rich/summary.json`: provide stable summary, budget, and benchmark-case evidence.
- Create `tests/fixtures/research-report/runs/arena/rl-v1/run-rich/events.jsonl`: provide score, KL, occupancy, usage, and resource evidence for visual inspection.
- Modify `README.md` only if it already documents report capabilities; otherwise no documentation duplication.

---

### Task 1: Preserve multi-axis score and operational evidence

**Files:**
- Modify: `scripts/report_builder.py:118-473`
- Test: `tests/test_report_builder.py`
- Create: `tests/fixtures/research-report/registry.toml`
- Create: `tests/fixtures/research-report/runs/arena/rl-v1/run-rich/summary.json`
- Create: `tests/fixtures/research-report/runs/arena/rl-v1/run-rich/events.jsonl`

**Interfaces:**
- Consumes: `derive_research(summary: dict, metrics: dict, events: list[dict]) -> dict`
- Produces: additive `score_history`, `coding_agent_history`, and `resource_history` lists in the returned research mapping.
- Produces score point keys: `event_index`, `act_id`, `coding_agent_act`, `episode`, `env_step`, `token`, `time_s`, `score`, `raw`, `evo`, `gain`, `status`.

- [ ] **Step 1: Write failing tests for score-axis fidelity**

Add a test whose `act_evaluation` events include all five axes and explicit
raw/evolved values:

```python
def test_score_history_preserves_axes_raw_evo_gain_without_fabrication(self):
    events = [
        {
            "event_type": "act_evaluation",
            "act_id": "a1",
            "coding_agent_act": 1,
            "episode": 3,
            "env_step": 12,
            "token": 400,
            "time_s": 8.5,
            "raw_score": 0.25,
            "evo_score": 0.50,
            "evaluation_status": "complete",
        },
        {
            "event_type": "act_evaluation",
            "act_id": "a2",
            "coding_agent_act": 2,
            "episode": None,
            "score": 0.75,
        },
    ]
    research = derive_research({}, {}, events)
    first, second = research["score_history"]
    self.assertEqual(first["coding_agent_act"], 1)
    self.assertEqual(first["episode"], 3)
    self.assertEqual(first["env_step"], 12)
    self.assertEqual(first["token"], 400)
    self.assertEqual(first["time_s"], 8.5)
    self.assertEqual(first["raw"], 0.25)
    self.assertEqual(first["evo"], 0.50)
    self.assertEqual(first["gain"], 0.25)
    self.assertIsNone(second["episode"])
    self.assertIsNone(second["raw"])
    self.assertIsNone(second["gain"])
```

Also update legacy score assertions to assert the additive keys rather than the
old reduced three-key dictionaries.

- [ ] **Step 2: Run the focused score test and verify it fails**

Run:

```bash
python -m unittest tests.test_report_builder.ResearchDashboardTests.test_score_history_preserves_axes_raw_evo_gain_without_fabrication -v
```

Expected: FAIL because `derive_research` currently drops all axes and
raw/evo/gain from `score_history`.

- [ ] **Step 3: Add strict finite helpers and rich score normalization**

Add:

```python
SCORE_AXES = ("coding_agent_act", "episode", "env_step", "token", "time_s")

def _strict_finite_number(value: Any) -> float | int | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return value

def _score_point(event: dict, event_index: int, fallback_act: int | None) -> dict:
    raw = _strict_finite_number(_first(event, "raw_score", "performance_raw"))
    evo = _strict_finite_number(
        _first(event, "evo_score", "benchmark_score", "score", "evaluation_win_rate")
    )
    gain = _strict_finite_number(_first(event, "gain", "performance_gain"))
    if gain is None and raw is not None and evo is not None:
        gain = float(evo) - float(raw)
    return {
        "event_index": event_index,
        "act_id": event.get("act_id"),
        "coding_agent_act": _strict_finite_number(
            event.get("coding_agent_act", fallback_act)
        ),
        "episode": _strict_finite_number(event.get("episode")),
        "env_step": _strict_finite_number(event.get("env_step")),
        "token": _strict_finite_number(event.get("token")),
        "time_s": _strict_finite_number(event.get("time_s")),
        "score": evo,
        "raw": raw,
        "evo": evo,
        "gain": gain,
        "status": event.get("evaluation_status", "complete" if evo is not None else "unknown"),
    }
```

Use `_score_point()` for score events. Preserve explicit incomplete events with
`score=None`. Normalize legacy summary history into the same additive shape,
using only its explicitly present axis. Do not copy one legacy `x` coordinate
into episode/env-step/token/time.

- [ ] **Step 4: Write failing coding-agent usage and resource tests**

```python
def test_usage_and_resource_history_preserve_reported_fields(self):
    events = [
        {
            "event_type": "coding_agent_act",
            "act_id": "a1",
            "provider": "codex",
            "status": "complete",
            "tool_call_count": 4,
            "prompt_tokens": 100,
            "completion_tokens": 25,
            "total_tokens": 125,
            "elapsed_time_s": 3.5,
        },
        {
            "event_type": "resource",
            "time_s": 1.0,
            "cpu_percent": 30.0,
            "rss_mb": 256.0,
        },
        {
            "event_type": "resource",
            "time_s": 2.0,
            "cpu_pct": 35.0,
            "rss_mb": 260.0,
            "gpu_util": 40.0,
            "gpu_mem_mb": 512.0,
        },
    ]
    research = derive_research({}, {}, events)
    self.assertEqual(research["coding_agent_history"][0]["total_tokens"], 125)
    self.assertEqual(research["coding_agent_history"][0]["tool_call_count"], 4)
    self.assertEqual(research["resource_history"][0]["cpu_percent"], 30.0)
    self.assertEqual(research["resource_history"][1]["cpu_percent"], 35.0)
    self.assertIsNone(research["resource_history"][0]["gpu_util"])
```

- [ ] **Step 5: Run the focused operational-evidence test and verify it fails**

Run:

```bash
python -m unittest tests.test_report_builder.ResearchDashboardTests.test_usage_and_resource_history_preserve_reported_fields -v
```

Expected: FAIL because those collections do not exist.

- [ ] **Step 6: Derive coding-agent and resource histories**

For `coding_agent_act`, preserve only finite numeric usage fields and explicit
metadata. Assign `coding_agent_act` from the stable observed act order when the
event has no explicit numeric coordinate. For `resource`, accept
`cpu_percent` first and `cpu_pct` only as a compatibility alias; preserve
missing GPU fields as `None`.

- [ ] **Step 7: Run all report-builder tests**

Run:

```bash
python -m unittest tests.test_report_builder -v
```

Expected: PASS.

- [ ] **Step 8: Add the stable rich visualization fixture**

Create one run named `run-rich` containing:

- two coding-agent acts with token/time/tool-call usage;
- three score observations with all five axes and explicit raw/evo/gain;
- two complete rich policy-KL episodes with aligned decisions and one
  incomplete episode;
- three occupancy observations;
- three CPU/RSS samples, with GPU fields on two samples;
- summary-level budget and per-case benchmark outcomes.

All event JSON numbers must be finite and every rich KL event must satisfy the
same trace/decision alignment contract tested above.

- [ ] **Step 9: Commit Task 1**

```bash
git add scripts/report_builder.py tests/test_report_builder.py tests/fixtures/research-report
git commit -m "feat: preserve research visualization evidence"
```

---

### Task 2: Preserve decision-level KL evidence and explicit filters

**Files:**
- Modify: `scripts/report_builder.py:330-453`
- Test: `tests/test_report_builder.py`

**Interfaces:**
- Consumes: validated rich `policy_kl_trace` events.
- Produces each `ig_history` item with `opponent_name`, `seed`, `player_id`,
  `decisions`, and existing episode scalar fields.
- Produces each decision with `decision_index`, `local_policy_kl`,
  `selected_action_id`, `legal_action_ids`, `old_probabilities`,
  `new_probabilities`, `context`, and `error`.
- Produces `ig_filters = {"episodes": [], "opponents": [], "players": [], "statuses": []}`.

- [ ] **Step 1: Write a failing rich-KL derivation test**

```python
def test_rich_policy_kl_preserves_aligned_decisions_and_filters(self):
    event = {
        "event_type": "policy_kl_trace",
        "episode": 7,
        "opponent_name": "level-3",
        "seed": 19,
        "player_id": "blue",
        "measurement_status": "complete",
        "decision_steps": 2,
        "trace": [0.1, 0.2],
        "decisions": [
            {
                "local_policy_kl": 0.1,
                "selected_action_id": "hold",
                "legal_action_ids": ["hold", "push"],
                "old_probabilities": [0.8, 0.2],
                "new_probabilities": [0.6, 0.4],
                "context": {"turn": 4},
            },
            {
                "local_policy_kl": 0.2,
                "selected_action_id": "push",
                "legal_action_ids": ["hold", "push"],
                "old_probabilities": [0.7, 0.3],
                "new_probabilities": [0.3, 0.7],
            },
        ],
    }
    research = derive_research({}, {}, [event])
    episode = research["ig_history"][0]
    self.assertEqual(episode["opponent_name"], "level-3")
    self.assertEqual(episode["player_id"], "blue")
    self.assertEqual(episode["decisions"][1]["decision_index"], 2)
    self.assertEqual(
        episode["decisions"][0]["new_probabilities"],
        [0.6, 0.4],
    )
    self.assertEqual(research["ig_filters"]["opponents"], ["level-3"])
    self.assertEqual(research["ig_filters"]["players"], ["blue"])
```

- [ ] **Step 2: Run the focused KL test and verify it fails**

Run:

```bash
python -m unittest tests.test_report_builder.ResearchDashboardTests.test_rich_policy_kl_preserves_aligned_decisions_and_filters -v
```

Expected: FAIL because the current reduced episode record discards decisions
and metadata.

- [ ] **Step 3: Validate aligned probability evidence**

Add a helper:

```python
def _normalise_kl_decision(decision: Any, expected_kl: float, index: int) -> dict | None:
    if not isinstance(decision, dict):
        return None
    local_kl = _strict_nonnegative_number(decision.get("local_policy_kl"))
    actions = decision.get("legal_action_ids")
    old = decision.get("old_probabilities")
    new = decision.get("new_probabilities")
    if local_kl is None or not math.isclose(local_kl, expected_kl, rel_tol=0.0, abs_tol=1e-12):
        return None
    if not isinstance(actions, list) or not actions or len(set(map(str, actions))) != len(actions):
        return None
    if not isinstance(old, list) or not isinstance(new, list) or len(old) != len(actions) or len(new) != len(actions):
        return None
    old_values = [_strict_nonnegative_number(value) for value in old]
    new_values = [_strict_nonnegative_number(value) for value in new]
    if any(value is None for value in old_values + new_values):
        return None
    return {
        "decision_index": index,
        "local_policy_kl": local_kl,
        "selected_action_id": decision.get("selected_action_id"),
        "legal_action_ids": actions,
        "old_probabilities": old_values,
        "new_probabilities": new_values,
        "context": decision.get("context"),
        "error": decision.get("error"),
    }
```

Use the helper only when rich decisions are present. Legacy trace-only events
retain scalar KL behavior with `decisions=[]`; malformed rich decisions keep
the whole episode incomplete, matching the current estimand-integrity rule.

- [ ] **Step 4: Populate explicit filter inventories**

Collect unique explicit values in stable first-seen order. Use `"unknown"` only
in the browser-facing option for missing metadata; do not write guessed values
back into episode records.

- [ ] **Step 5: Extend malformed-decision regression assertions**

For every rich malformed event already covered by
`test_invalid_rich_policy_kl_events_remain_explicit_chart_gaps`, assert:

```python
self.assertEqual(point["decisions"], [])
```

and verify no malformed probability vector is serialized into `data.json`.

- [ ] **Step 6: Run all report-builder tests**

Run:

```bash
python -m unittest tests.test_report_builder -v
```

Expected: PASS.

- [ ] **Step 7: Commit Task 2**

```bash
git add scripts/report_builder.py tests/test_report_builder.py
git commit -m "feat: retain decision-level policy KL evidence"
```

---

### Task 3: Generate exact run-detail routes and payloads

**Files:**
- Create: `scripts/templates/run.html`
- Modify: `scripts/report_builder.py:590-735`
- Modify: `scripts/templates/index.html:80-88`
- Modify: `scripts/templates/game.html:15-17`
- Modify: `scripts/templates/agent.html:14-16`
- Test: `tests/test_report_builder.py`

**Interfaces:**
- Consumes: `RunData.research`, `_public_run(run)`, and safe Jinja `tojson`.
- Produces: `/<game>/<agent>/runs/<run_id>/index.html`.
- Produces: exact relative links from overview/game/agent ledgers.
- Produces: run-page payload containing `score_history`, `ig_history`,
  `occupancy_history`, `coding_agent_history`, `resource_history`, budget,
  quality, benchmark cases, metadata, and explicit filter options.

- [ ] **Step 1: Write a failing route-generation test**

```python
def test_build_generates_exact_run_detail_and_links(self):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        self._make_data(root)
        output = root / "site"
        build_site(root, output)
        run_page = output / "arena" / "rl-v1" / "runs" / "run-1" / "index.html"
        self.assertTrue(run_page.exists())
        html = run_page.read_text()
        self.assertIn("Run run-1", html)
        self.assertIn("Performance by budget axis", html)
        self.assertIn("Trajectory KL by episode", html)
        self.assertIn("Decision policy KL", html)
        self.assertIn("Coding-agent usage", html)
        self.assertIn("Runtime resources", html)
        self.assertIn("arena/rl-v1/runs/run-1/index.html", (output / "index.html").read_text())
```

- [ ] **Step 2: Run the focused route test and verify it fails**

Run:

```bash
python -m unittest tests.test_report_builder.ResearchDashboardTests.test_build_generates_exact_run_detail_and_links -v
```

Expected: FAIL because `run.html` and the route do not exist.

- [ ] **Step 3: Add a safe path-segment helper**

Use a deterministic URL segment function that rejects traversal and escapes
filesystem-hostile characters rather than writing arbitrary IDs directly:

```python
def _path_segment(value: Any) -> str:
    text = str(value)
    safe = "".join(ch if ch.isalnum() or ch in "-._" else "-" for ch in text)
    safe = safe.strip(".-")
    return safe or "unknown"

def _run_href(run: RunData) -> str:
    return "/".join(
        _path_segment(value) for value in (run.game, run.agent, "runs", run.run_id)
    ) + "/index.html"
```

Expose `run_href` as an additive property in `_public_run()` or as a Jinja
global. Use the same helper for writing and linking so the route cannot drift.

- [ ] **Step 4: Generate run pages**

Inside the existing game/agent loop, render:

```python
render(
    "run.html",
    _run_href(run),
    depth=4,
    run=run,
    run_payload=_public_run(run),
)
```

The template must render evidence-owned headings and empty states even when each
new list is empty. It embeds one safe JSON payload for client-side selectors.

- [ ] **Step 5: Link all ledgers to exact run pages**

Replace aggregate-agent row links with route links computed from `run_href`.
Keep agent chips and ordinary navigation unchanged.

- [ ] **Step 6: Extend `data.json` additively**

Keep existing keys. Add only chart-ready dashboard axes if needed; each public
run already carries the complete additive `research` mapping. Verify
`allow_nan=False` still succeeds.

- [ ] **Step 7: Run report tests**

Run:

```bash
python -m unittest tests.test_report_builder -v
```

Expected: PASS.

- [ ] **Step 8: Commit Task 3**

```bash
git add scripts/report_builder.py scripts/templates/run.html scripts/templates/index.html scripts/templates/game.html scripts/templates/agent.html tests/test_report_builder.py
git commit -m "feat: add research run detail reports"
```

---

### Task 4: Add reusable interactive research charts

**Files:**
- Modify: `scripts/report_builder.py:641-660`
- Modify: `scripts/templates/base.html`
- Modify: `scripts/templates/index.html`
- Modify: `scripts/templates/run.html`
- Test: `tests/test_report_builder.py`

**Interfaces:**
- Consumes: safe JSON payloads emitted by Task 3.
- Produces: `AgentBench.multiAxisScore(config)`,
  `AgentBench.episodeExplorer(config)`,
  `AgentBench.distributionChart(id, decision)`,
  and reusable multi-series chart configuration.
- Controls use `data-*` attributes and element IDs scoped by the run page.

- [ ] **Step 1: Write failing generated-HTML/chart-contract tests**

```python
def test_run_page_exposes_axis_filters_and_chart_contract(self):
    # Build the rich fixture site first.
    html = run_page.read_text()
    charts = (output / "assets" / "charts.js").read_text()
    for axis in ("coding_agent_act", "episode", "env_step", "token", "time_s"):
        self.assertIn(f'value="{axis}"', html)
    self.assertIn('id="episodeFilter"', html)
    self.assertIn('id="opponentFilter"', html)
    self.assertIn('id="playerFilter"', html)
    self.assertIn('id="statusFilter"', html)
    self.assertIn("multiAxisScore", charts)
    self.assertIn("episodeExplorer", charts)
    self.assertIn("distributionChart", charts)
    self.assertIn("spanGaps:false", charts)
```

- [ ] **Step 2: Run the focused chart-contract test and verify it fails**

Run:

```bash
python -m unittest tests.test_report_builder.ResearchDashboardTests.test_run_page_exposes_axis_filters_and_chart_contract -v
```

Expected: FAIL because the controls and helpers do not exist.

- [ ] **Step 3: Implement the score-axis selector**

`multiAxisScore` must:

1. read one immutable score-point array;
2. select only points with finite chosen x and finite y for each metric;
3. create separate `raw`, `evolved`, and `gain` datasets;
4. sort by x then `event_index`;
5. destroy the old Chart instance before rerendering;
6. label x with the exact selected unit;
7. set score y to `[0, 1]`, while gain uses a symmetric or unconstrained
   secondary axis;
8. leave absent series absent.

Use a labelled horizontal raw baseline only when the run has summary-level raw
but no point-level raw. Do not convert that baseline into observations.

- [ ] **Step 4: Implement episode/decision filters**

`episodeExplorer` filters episodes by exact string equality on available
opponent/player/status fields and repopulates episode choices. Selecting an
episode rerenders:

- local KL vs `decision_index`;
- exact old/new distribution bars for the selected decision;
- selected action, support, context, and error text;
- trajectory episode evidence table.

Use `textContent`, not `innerHTML`, for event-derived context.

- [ ] **Step 5: Render occupancy, usage, and resource charts**

Render:

- occupancy shift vs episode;
- prompt/completion/total tokens and tool calls vs coding-agent act;
- elapsed time vs coding-agent act;
- CPU percent vs wall time;
- RSS/VMS MB vs wall time;
- GPU utilization and GPU memory only when finite observations exist.

Different units receive separate chart panels or y axes. Empty collections show
evidence-specific empty states.

- [ ] **Step 6: Add compact responsive controls and inspector styles**

In `base.html`, add `.control-row`, `.control`, `.chart-stack`,
`.inspector-grid`, `.distribution-table`, and narrow-width rules using existing
theme tokens. Preserve reduced-motion behavior, keyboard labels, canvas
`aria-label`s, and table access.

- [ ] **Step 7: Upgrade overview and run pages**

The overview score panel gets the axis selector and cross-run evolved score
series. The run page gets all panels from the approved spec, with decision and
distribution views below episode trajectory KL.

- [ ] **Step 8: Run all tests and inspect forbidden serialization**

Run:

```bash
python -m unittest discover -s tests -v
rg -n "NaN|Infinity|&#34;" _site
```

Expected: tests PASS; `rg` returns no matches on a generated fixture site.

- [ ] **Step 9: Commit Task 4**

```bash
git add scripts/report_builder.py scripts/templates/base.html scripts/templates/index.html scripts/templates/run.html tests/test_report_builder.py
git commit -m "feat: visualize research evidence curves"
```

---

### Task 5: Verify compatibility, visual output, and documentation

**Files:**
- Modify: `README.md` only if its report-capability section is stale.
- Modify: `tests/test_report_builder.py` only for regressions found during verification.

**Interfaces:**
- Consumes: complete static report implementation.
- Produces: passing full test suite, inspected desktop/narrow output, and concise report-capability documentation.

- [ ] **Step 1: Add a legacy summary-only compatibility test**

```python
def test_legacy_summary_only_run_renders_explicit_empty_research_panels(self):
    # Fixture has summary.json benchmark_score only and no events.jsonl.
    build_site(root, output)
    html = run_page.read_text()
    self.assertIn("Benchmark score", html)
    self.assertIn("No decision-level policy evidence", html)
    self.assertIn("No coding-agent usage events", html)
    self.assertIn("No runtime resource samples", html)
```

- [ ] **Step 2: Run the complete unit test suite**

Run:

```bash
python -m unittest discover -s tests -v
```

Expected: all tests PASS.

- [ ] **Step 3: Generate a fixture report**

Run:

```bash
python scripts/report_builder.py --data-dir tests/fixtures/research-report --output /tmp/agentbench-ci-visual-check
```

Expected: builder prints the number of runs/games and exits zero.

- [ ] **Step 4: Inspect generated pages**

Inspect:

- `/tmp/agentbench-ci-visual-check/index.html`
- one game page;
- one agent page;
- one run page;
- `compare.html`;
- `data.json`;
- `assets/charts.js`.

Verify desktop and narrow layouts, selector behavior, exact units, explicit
gaps, distribution alignment, empty states, and run links.

- [ ] **Step 5: Run static integrity checks**

Run:

```bash
git diff --check
python -m compileall scripts tests
rg -n "NaN|Infinity|undefined|TODO|TBD" /tmp/agentbench-ci-visual-check
```

Expected: no diff errors, compilation succeeds, and generated output contains no
invalid numeric literals or unfinished copy.

- [ ] **Step 6: Update capability documentation if required**

If README currently lists CI charts, replace that list with the implemented
overview/run-detail split and explicitly state:

- no confidence intervals in the current phase;
- trajectory KL and occupancy are separate;
- axes and filters require explicit first-hand fields.

If README has no such section, skip this edit rather than adding duplicate
documentation.

- [ ] **Step 7: Request code review and address only verified findings**

Use `superpowers:requesting-code-review`, inspect the diff against
`3141dae`, and fix any correctness, scientific-integrity, security, or
compatibility finding. Rerun the complete suite after every fix.

- [ ] **Step 8: Commit verification/documentation fixes**

```bash
git add README.md tests/test_report_builder.py scripts
git commit -m "docs: document CI research visualizations"
```

Skip this commit if verification causes no changes.

- [ ] **Step 9: Push the independent CI branch**

Confirm the intended CI/Results remote from `git remote -v`, then push
`worktree/ci-report` without touching or merging local `main`.
