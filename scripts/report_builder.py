#!/usr/bin/env python3
"""Build static HTML report site from agentbench data.

Usage: python scripts/report_builder.py --data-dir ./ --output ./_site
"""

import argparse, hashlib, json, math, sys, tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import jinja2
except ImportError:
    jinja2 = None

KL_EPSILON = 0.01
KL_DIRECTION = "new||old"
KL_ROLLOUT_SOURCE = "new_policy"
KL_ESTIMAND = "epsilon_regularized_local_kl_sum_under_new_policy_occupancy"
PROTOCOL_VERSION = "24-miracle-research-v1"
BENCHMARK_VERSION = "24m-frozen-v1"
MANIFEST_SCHEMA_VERSION = "24-miracle-research-manifest-v1"
SEED_MIN = 0
SEED_MAX = 0x7FFF_FFFF
APPROVED_MIRACLE_MANIFESTS = {BENCHMARK_VERSION: frozenset()}
KNOWN_BLOCKED_MIRACLE_MANIFESTS = {
    BENCHMARK_VERSION: frozenset({
        "0eaa88a77ff215381f5058024cc0028b2cffe195094c2a4d2b86795e189ad9d0"
    })
}
TRAIN_OPPONENTS = ("rank01", "rank03", "rank04", "rank06", "rank07", "rank08", "rank11", "rank12", "rank14", "rank15")
VALIDATION_OPPONENTS = ("rank05", "rank09", "rank13")
TEST_OPPONENTS = ("rank02", "rank10", "rank16")

# =============================================================================
# Data model
# =============================================================================

@dataclass
class RunData:
    run_id: str; game: str; agent: str; type: str; path: str
    created: str = ""; git_commit: str = ""
    metrics: dict = field(default_factory=dict)
    raw_summary: dict = field(default_factory=dict)
    raw_metadata: dict = field(default_factory=dict)
    research: dict = field(default_factory=dict)

    @property
    def best_elo(self) -> float|None: return self.metrics.get("best_elo")
    @property
    def final_elo(self) -> float|None: return self.metrics.get("final_elo")
    @property
    def wall_hours(self) -> float|None: return self.metrics.get("wall_hours")
    @property
    def total_steps(self) -> int|None: return self.metrics.get("total_steps")
    @property
    def win_rate(self) -> float|None: return self.metrics.get("win_rate")
    @property
    def elo_history(self) -> list: return self.raw_summary.get("elo_history", [])
    @property
    def h2h(self) -> dict: return self.raw_summary.get("h2h", {})

@dataclass
class GameData:
    name: str
    agents: list = field(default_factory=list)
    runs: list = field(default_factory=list)

# =============================================================================
# Data loading
# =============================================================================

def load_registry(data_dir: Path) -> list:
    p = data_dir / "registry.toml"
    if not p.exists(): return []
    registry = tomllib.loads(p.read_text(encoding="utf-8"))
    runs = registry.get("runs", [])
    if not isinstance(runs, list):
        raise ValueError("registry runs must be a list")
    if any(not isinstance(entry, dict) for entry in runs):
        raise ValueError("every registry entry must be an object")
    return runs


def _reject_nonstandard_json_constant(value):
    raise ValueError(f"non-standard JSON numeric constant: {value}")


def _strict_json_loads(text):
    return json.loads(text, parse_constant=_reject_nonstandard_json_constant)


def _load_events(path: Path) -> list[dict]:
    events = []
    if not path.is_file():
        return events
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            value = _strict_json_loads(line)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid events.jsonl line {line_number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"events.jsonl line {line_number} is not an object")
        events.append(value)
    return events


def _strict_nonnegative(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0.0 else None


def _strict_integer(value, label, *, minimum=None, maximum=None):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} is below {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} is above {maximum}")
    return value


def _trapezoid_auc(points):
    """Integrate complete adjacent points; missing scores split the curve."""
    total = 0.0
    previous = None
    for x, score in points:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            previous = None
            continue
        x = float(x)
        if not math.isfinite(x) or score is None:
            previous = None
            continue
        score = _strict_nonnegative(score)
        if score is None:
            previous = None
            continue
        if previous is not None:
            px, py = previous
            if x < px:
                raise ValueError("AUC coordinates must be non-decreasing")
            total += (x - px) * (py + score) / 2.0
        previous = (x, score)
    return total


def _probability_vector(distribution, action_ids, label):
    if not isinstance(distribution, dict):
        raise ValueError(f"{label} must be an action-ID mapping")
    if set(distribution) != set(action_ids):
        raise ValueError(f"{label} support does not match legal_action_ids")
    values = []
    for action_id in action_ids:
        value = distribution[action_id]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} contains a non-numeric probability")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"{label} probabilities must be finite and non-negative")
        values.append(number)
    if not math.isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"{label} probabilities must sum to 1")
    return values


def _decision_kl(decision, index):
    if not isinstance(decision, dict):
        raise ValueError(f"decision {index} must be an object")
    required = {
        "decision_step", "context_ref", "action_schema_version", "support_id",
        "legal_action_ids", "selected_action_id", "new_distribution",
        "old_distribution", "errors",
    }
    missing = sorted(required - set(decision))
    if missing:
        raise ValueError(f"decision {index} missing fields: {missing}")
    decision_step = _strict_integer(
        decision["decision_step"], "decision_step", minimum=1
    )
    if decision_step != index:
        raise ValueError(
            f"decision {index} has non-sequential decision_step"
        )
    action_ids = decision["legal_action_ids"]
    if (
        not isinstance(action_ids, list) or not action_ids
        or any(not isinstance(item, str) or not item for item in action_ids)
        or len(set(action_ids)) != len(action_ids)
    ):
        raise ValueError(f"decision {index} has invalid legal_action_ids")
    if decision["selected_action_id"] not in action_ids:
        raise ValueError(f"decision {index} selected an illegal action")
    for field in ("context_ref", "action_schema_version", "support_id"):
        if not isinstance(decision[field], str) or not decision[field]:
            raise ValueError(f"decision {index} has no {field}")
    if decision["errors"] != []:
        raise ValueError(f"decision {index} contains measurement errors")
    new = _probability_vector(decision["new_distribution"], action_ids, "new_distribution")
    old = _probability_vector(decision["old_distribution"], action_ids, "old_distribution")
    size = len(action_ids)
    new = [(1.0 - KL_EPSILON) * value + KL_EPSILON / size for value in new]
    old = [(1.0 - KL_EPSILON) * value + KL_EPSILON / size for value in old]
    value = sum(p * math.log(p / q) for p, q in zip(new, old) if p > 0.0)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"decision {index} produced invalid KL")
    if "local_policy_kl" in decision:
        uploaded = decision["local_policy_kl"]
        if (
            isinstance(uploaded, bool)
            or not isinstance(uploaded, (int, float))
            or not math.isfinite(float(uploaded))
            or not math.isclose(float(uploaded), value, rel_tol=1e-9, abs_tol=1e-9)
        ):
            raise ValueError(f"decision {index} uploaded local KL disagrees")
    return value


def _validate_uploaded_kl(event, field, expected):
    if field not in event:
        return
    uploaded = event[field]
    if (
        isinstance(uploaded, bool)
        or not isinstance(uploaded, (int, float))
        or not math.isfinite(float(uploaded))
        or not math.isclose(float(uploaded), expected, rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise ValueError(f"uploaded {field} disagrees with recomputed KL")


def _expected_frozen_cases():
    return {
        f"24m-test-{opponent}-c{camp}-m{map_type}-d{day}-r{repeat:02d}": {
            "opponent": opponent,
            "evaluated_agent_camp": camp,
            "map_type": map_type,
            "day_time": day,
            "repeat": repeat,
        }
        for opponent in TEST_OPPONENTS
        for camp in (0, 1)
        for map_type in (0, 1)
        for day in (0, 1)
        for repeat in (1, 2, 3)
    }


def _validate_case_identity(record, expected, label):
    if not isinstance(record, dict):
        raise ValueError(f"{label} must be an object")
    case_id = record.get("case_id")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError(f"{label} has invalid case_id")
    opponent = record.get("opponent")
    if not isinstance(opponent, str) or opponent != expected["opponent"]:
        raise ValueError(f"{label} has wrong opponent")
    for field, allowed in (
        ("evaluated_agent_camp", (0, 1)),
        ("map_type", (0, 1)),
        ("day_time", (0, 1)),
        ("repeat", (1, 2, 3)),
    ):
        actual = _strict_integer(record.get(field), f"{label} {field}")
        if actual not in allowed:
            raise ValueError(f"{label} {field} is outside the frozen range")
        if actual != expected[field]:
            raise ValueError(f"{label} has wrong {field}")


def _validate_seed_bundle(value, label):
    names = {"logic_seed", "evaluated_agent_seed", "opponent_seed"}
    if not isinstance(value, dict):
        raise ValueError(f"{label} seed bundle must be an object")
    if set(value) != names:
        missing = sorted(names - set(value))
        extra = sorted(set(value) - names)
        detail = missing[0] if missing else f"unexpected fields {extra}"
        raise ValueError(f"{label} seed bundle is invalid: {detail}")
    return {
        name: _strict_integer(
            value[name], f"{label} {name}", minimum=SEED_MIN, maximum=SEED_MAX
        )
        for name in sorted(names)
    }


def _load_research_manifest(run_path):
    path = run_path / "research_manifest.json"
    if not path.is_file():
        return None, None
    try:
        payload = path.read_bytes()
        text = payload.decode("utf-8", errors="strict")
        manifest = _strict_json_loads(text)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"invalid research_manifest.json in {run_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"research_manifest.json in {run_path} must be an object")
    canonical = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    if payload != canonical:
        raise ValueError(
            f"research_manifest.json in {run_path} is not canonical UTF-8 JSON"
        )
    return manifest, hashlib.sha256(payload).hexdigest()


def _validate_research_manifest(
    summary,
    manifest,
    actual_sha256,
    expected_population,
    evaluation_status,
):
    referenced_sha = summary.get("research_manifest_sha256")
    if manifest is None:
        if evaluation_status == "complete":
            if not isinstance(referenced_sha, str) or not referenced_sha:
                raise ValueError(
                    "complete evaluation requires research_manifest_sha256"
                )
            raise ValueError(
                "complete evaluation requires research_manifest.json"
            )
        return {}, {
            "protocol_version": summary.get("protocol_version"),
            "research_manifest_sha256": None,
            "manifest_status": "missing",
            "manifest_declared_ready": False,
            "manifest_approved": False,
            "manifest_approval_status": "missing",
            "authoritative_ready": False,
            "randomness_status": "blocked",
            "manifest_blockers": ["research_manifest.json is missing"],
        }

    if (
        not isinstance(referenced_sha, str)
        or len(referenced_sha) != 64
        or any(character not in "0123456789abcdef" for character in referenced_sha)
    ):
        raise ValueError("research_manifest_sha256 must be a lowercase SHA-256")
    if referenced_sha != actual_sha256:
        raise ValueError("research manifest SHA-256 disagrees with file bytes")

    if manifest.get("manifest_schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("research manifest has wrong manifest_schema_version")
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("research manifest has wrong protocol_version")
    if summary.get("protocol_version") != manifest["protocol_version"]:
        raise ValueError("summary protocol_version disagrees with manifest")
    if manifest.get("benchmark_version") != BENCHMARK_VERSION:
        raise ValueError("research manifest has wrong benchmark_version")
    if summary.get("benchmark_version") != manifest["benchmark_version"]:
        raise ValueError("summary benchmark_version disagrees with manifest")
    if manifest.get("population") != expected_population:
        raise ValueError("research manifest population disagrees with frozen split")
    if manifest.get("seed_contract") != {
        "type": "integer",
        "minimum": SEED_MIN,
        "maximum": SEED_MAX,
        "bool_allowed": False,
    }:
        raise ValueError("research manifest seed contract is invalid")
    if manifest.get("trajectory_kl") != {
        "required": True,
        "epsilon": KL_EPSILON,
        "direction": KL_DIRECTION,
        "rollout_source": KL_ROLLOUT_SOURCE,
        "decision_change_rate": "not_collected",
        "failure_policy": "mark_measurement_incomplete",
    }:
        raise ValueError("research manifest trajectory_kl contract is invalid")
    if manifest.get("optimization_class") != {
        "name": "heuristic_learning",
        "criterion": "no_backpropagation_or_gradient_updates",
    }:
        raise ValueError("research manifest optimization_class is invalid")

    frozen = manifest.get("frozen_test")
    if not isinstance(frozen, dict):
        raise ValueError("research manifest frozen_test must be an object")
    case_count = _strict_integer(
        frozen.get("case_count"), "research manifest case_count", minimum=0
    )
    cases = frozen.get("cases")
    if case_count != 72 or not isinstance(cases, list) or len(cases) != 72:
        raise ValueError("research manifest must contain exactly 72 cases")
    if _strict_integer(frozen.get("repeats"), "research manifest repeats") != 3:
        raise ValueError("research manifest repeats must be 3")
    if frozen.get("case_definition") != [
        "opponent_version",
        "evaluated_agent_camp",
        "map_type",
        "day_time",
        "repeat",
    ]:
        raise ValueError("research manifest case_definition is invalid")
    if frozen.get("requires_controllable_randomness") is not True:
        raise ValueError("research manifest must require controllable randomness")

    expected = _expected_frozen_cases()
    manifest_cases = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"research manifest case {index} must be an object")
        case_id = case.get("case_id")
        if case_id not in expected:
            raise ValueError(f"research manifest has unknown case {case_id!r}")
        if case_id in manifest_cases:
            raise ValueError(f"research manifest has duplicate case {case_id}")
        _validate_case_identity(case, expected[case_id], f"manifest case {case_id}")
        manifest_cases[case_id] = _validate_seed_bundle(
            case.get("seeds"), f"manifest case {case_id}"
        )

    authoritative_ready = frozen.get("authoritative_ready")
    if not isinstance(authoritative_ready, bool):
        raise ValueError("research manifest authoritative_ready must be boolean")
    audit = frozen.get("determinism_audit")
    if not isinstance(audit, dict) or set(audit) != set(TEST_OPPONENTS):
        raise ValueError("research manifest determinism_audit has wrong opponents")
    unqualified = []
    for opponent in TEST_OPPONENTS:
        item = audit[opponent]
        if not isinstance(item, dict) or not isinstance(item.get("qualified"), bool):
            raise ValueError(f"research manifest audit for {opponent} is invalid")
        if item["qualified"] is not True:
            unqualified.append(opponent)
    blockers = frozen.get("blockers")
    if (
        not isinstance(blockers, list)
        or any(not isinstance(item, str) or not item for item in blockers)
    ):
        raise ValueError("research manifest blockers must be a string list")

    manifest_status = manifest.get("status")
    manifest_declared_ready = (
        manifest_status == "AUTHORITATIVE_READY"
        and authoritative_ready is True
        and not unqualified
        and not blockers
    )
    if not isinstance(APPROVED_MIRACLE_MANIFESTS, dict):
        raise ValueError("approved manifest allowlist must be a mapping")
    known_blocked = actual_sha256 in KNOWN_BLOCKED_MIRACLE_MANIFESTS.get(
        BENCHMARK_VERSION, ()
    )
    approved_digests = APPROVED_MIRACLE_MANIFESTS.get(BENCHMARK_VERSION, ())
    manifest_approved = (
        not known_blocked and actual_sha256 in approved_digests
    )
    verified_ready = manifest_declared_ready and manifest_approved
    if evaluation_status == "complete":
        if known_blocked:
            raise ValueError(
                "complete evaluation manifest digest is known-blocked"
            )
        if authoritative_ready is not True:
            raise ValueError(
                "complete evaluation requires manifest authoritative_ready=true"
            )
        if unqualified:
            raise ValueError(
                f"complete evaluation has unqualified opponent {unqualified[0]}"
            )
        if blockers:
            raise ValueError("complete evaluation requires empty manifest blockers")
        if manifest_status != "AUTHORITATIVE_READY":
            raise ValueError(
                "complete evaluation requires AUTHORITATIVE_READY manifest status"
            )
        if not manifest_approved:
            raise ValueError(
                "complete evaluation manifest digest is not independently approved"
            )
    return manifest_cases, {
        "protocol_version": manifest["protocol_version"],
        "research_manifest_sha256": actual_sha256,
        "manifest_status": manifest_status,
        "manifest_declared_ready": manifest_declared_ready,
        "manifest_approved": manifest_approved,
        "manifest_approval_status": (
            "known-blocked"
            if known_blocked
            else "approved"
            if manifest_approved
            else "unapproved"
        ),
        "authoritative_ready": verified_ready,
        "randomness_status": (
            "verified-ready"
            if verified_ready
            else "blocked"
            if known_blocked
            else "unapproved"
            if manifest_declared_ready
            else "blocked"
        ),
        "manifest_blockers": blockers,
    }


def _validate_research_summary(
    summary,
    research_manifest=None,
    manifest_sha256=None,
):
    evaluation_status = summary.get("evaluation_status", "unknown")
    if evaluation_status not in {"complete", "incomplete", "failed", "unknown"}:
        raise ValueError("unknown evaluation_status")
    if (
        evaluation_status == "complete"
        and summary.get("protocol_version") != PROTOCOL_VERSION
    ):
        raise ValueError(
            f"complete evaluation protocol_version must be {PROTOCOL_VERSION!r}"
        )
    if (
        evaluation_status == "complete"
        and summary.get("benchmark_version") != BENCHMARK_VERSION
    ):
        raise ValueError(
            f"complete evaluation benchmark_version must be {BENCHMARK_VERSION!r}"
        )
    population = summary.get("population")
    if not isinstance(population, dict):
        config = summary.get("config", {})
        population = config.get("population") if isinstance(config, dict) else None
    expected_population = {
        "train": list(TRAIN_OPPONENTS),
        "validation": list(VALIDATION_OPPONENTS),
        "test": list(TEST_OPPONENTS),
    }
    if population != expected_population:
        raise ValueError("research population does not match the frozen split")
    manifest_cases, manifest_display = _validate_research_manifest(
        summary,
        research_manifest,
        manifest_sha256,
        expected_population,
        evaluation_status,
    )
    results = summary.get("benchmark_results")
    if not isinstance(results, list):
        raise ValueError("benchmark_results must be a list")
    expected = _expected_frozen_cases()
    seen = set()
    coverage = {"complete": 0, "failed": 0, "incomplete": 0, "total": len(results)}
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            raise ValueError(f"benchmark result {index} is not an object")
        case_id = result.get("case_id")
        if case_id not in expected:
            raise ValueError(f"unknown frozen case: {case_id!r}")
        if case_id in seen:
            raise ValueError(f"duplicate frozen case: {case_id}")
        seen.add(case_id)
        _validate_case_identity(
            result, expected[case_id], f"frozen case {case_id}"
        )
        if (
            "status" in result
            and "evaluation_status" in result
            and result["status"] != result["evaluation_status"]
        ):
            raise ValueError(f"frozen case {case_id} status fields disagree")
        status = result.get("status", result.get("evaluation_status"))
        if status not in {"complete", "failed", "incomplete"}:
            raise ValueError(f"frozen case {case_id} has invalid status")
        if (
            "result" in result
            and "outcome" in result
            and result["result"] != result["outcome"]
        ):
            raise ValueError(f"frozen case {case_id} result fields disagree")
        outcome = result.get("result", result.get("outcome"))
        if status == "complete" and outcome not in {"win", "loss", "draw"}:
            raise ValueError(
                f"complete frozen case {case_id} requires a terminal result"
            )
        if outcome is not None and outcome not in {"win", "loss", "draw", "error"}:
            raise ValueError(f"frozen case {case_id} has invalid result")
        if status == "complete":
            result_seeds = _validate_seed_bundle(
                result.get("seeds"), f"frozen case {case_id}"
            )
            if manifest_cases and result_seeds != manifest_cases[case_id]:
                raise ValueError(
                    f"frozen case {case_id} seeds disagree with manifest"
                )
        coverage[status] += 1
    if evaluation_status == "complete" and (
        seen != set(expected) or coverage["complete"] != 72
    ):
        raise ValueError("complete evaluation must contain 72 complete unique frozen cases")
    return population, results, coverage, evaluation_status, manifest_display


def _empty_research() -> dict:
    return {
        "benchmark_score": None, "raw_score": None, "evo_score": None,
        "gain": None, "evaluation_status": "unknown",
        "protocol_version": None, "benchmark_version": None,
        "research_manifest_sha256": None, "manifest_status": "missing",
        "manifest_declared_ready": False, "manifest_approved": False,
        "manifest_approval_status": "missing",
        "authoritative_ready": False, "randomness_status": "blocked",
        "manifest_blockers": [], "budget": {}, "auc": {},
        "kl_history": [], "population": {}, "benchmark_results": [],
        "case_coverage": {},
    }


def _derive_non_miracle_research(summary: dict) -> dict:
    """Preserve another game's research fields without applying Miracle rules."""

    if not any(
        key in summary for key in (
            "protocol_version", "benchmark_version", "population", "benchmark_results",
            "benchmark_score", "raw_score", "evo_score", "gain",
            "evaluation_status", "budget",
        )
    ):
        return _empty_research()
    population = summary.get("population")
    if not isinstance(population, dict):
        config = summary.get("config", {})
        population = config.get("population", {}) if isinstance(config, dict) else {}
    results = summary.get("benchmark_results", [])
    coverage = {}
    if isinstance(results, list):
        coverage = {"complete": 0, "failed": 0, "incomplete": 0, "total": len(results)}
        for result in results:
            if isinstance(result, dict):
                status = result.get("status", result.get("evaluation_status"))
                if status in {"complete", "failed", "incomplete"}:
                    coverage[status] += 1
    raw_score = summary.get("raw_score")
    evo_score = summary.get("evo_score", summary.get("benchmark_score"))
    gain = summary.get("gain")
    if gain is None and raw_score is not None and evo_score is not None:
        gain = float(evo_score) - float(raw_score)
    return {
        "benchmark_score": summary.get("benchmark_score", evo_score),
        "raw_score": raw_score,
        "evo_score": evo_score,
        "gain": gain,
        "evaluation_status": summary.get("evaluation_status", "unknown"),
        "protocol_version": summary.get("protocol_version"),
        "benchmark_version": summary.get("benchmark_version"),
        "research_manifest_sha256": summary.get("research_manifest_sha256"),
        "manifest_status": "not_applicable",
        "manifest_declared_ready": False,
        "manifest_approved": False,
        "manifest_approval_status": "not_applicable",
        "authoritative_ready": False,
        "randomness_status": "not_applicable",
        "manifest_blockers": [],
        "budget": summary.get("budget", {}),
        "auc": {},
        "kl_history": [],
        "population": population,
        "benchmark_results": results,
        "case_coverage": coverage,
    }


def _derive_research(
    game: str,
    summary: dict,
    events: list[dict],
    research_manifest=None,
    manifest_sha256=None,
) -> dict:
    """Derive CI display data from first-hand summary and event records."""
    research_event = any(
        event.get("event_type", event.get("event")) == "policy_kl_trace"
        for event in events
    )
    if not research_event and not any(
        key in summary for key in ("benchmark_version", "population", "benchmark_results")
    ):
        return _empty_research()
    if game != "24_miracle":
        return _derive_non_miracle_research(summary)
    (
        population,
        benchmark_results,
        case_coverage,
        evaluation_status,
        manifest_display,
    ) = (
        _validate_research_summary(
            summary,
            research_manifest,
            manifest_sha256,
        )
    )
    kl_history = []
    last_kl_episode = 0
    evaluation_points = []
    for index, event in enumerate(events, start=1):
        event_type = event.get("event_type", event.get("event"))
        if event_type == "policy_kl_trace":
            episode = event.get("episode")
            if (
                not isinstance(episode, int)
                or isinstance(episode, bool)
                or episode <= 0
            ):
                raise ValueError("policy_kl_trace episode must be a positive integer")
            if episode <= last_kl_episode:
                raise ValueError(
                    "policy_kl_trace episodes must be unique and strictly increasing"
                )
            last_kl_episode = episode
            decision_steps = event.get("decision_steps")
            status = event.get("measurement_status", event.get("status"))
            if (
                "measurement_status" in event
                and "status" in event
                and event["measurement_status"] != event["status"]
            ):
                raise ValueError("policy_kl_trace status fields disagree")
            if status not in {"complete", "incomplete", "failed"}:
                raise ValueError("policy_kl_trace has invalid measurement_status")
            values = []
            decisions = event.get("decisions")
            if status == "complete":
                for field in ("version_before", "version_after"):
                    if not isinstance(event.get(field), str) or not event[field]:
                        raise ValueError(f"complete KL has no {field}")
                if event.get("epsilon") != KL_EPSILON:
                    raise ValueError("complete KL must use epsilon=0.01")
                if event.get("direction") != KL_DIRECTION:
                    raise ValueError("complete KL must use KL(new || old)")
                if event.get("rollout_source") != KL_ROLLOUT_SOURCE:
                    raise ValueError("complete KL must use new-policy rollout")
                if event.get("estimand") != KL_ESTIMAND:
                    raise ValueError("complete KL has the wrong estimand")
                if event.get("log_base") != "e":
                    raise ValueError("complete KL must use natural logarithms")
                if event.get("errors") != []:
                    raise ValueError("complete KL contains episode errors")
                if (
                    not isinstance(decision_steps, int)
                    or isinstance(decision_steps, bool)
                    or decision_steps <= 0
                    or not isinstance(decisions, list)
                    or len(decisions) != decision_steps
                ):
                    raise ValueError("complete KL decisions are missing or misaligned")
                values = [
                    _decision_kl(decision, offset)
                    for offset, decision in enumerate(decisions, start=1)
                ]
            total = sum(values) if status == "complete" else None
            if status == "complete":
                trace = event.get("trace")
                if trace is not None:
                    if not isinstance(trace, list) or len(trace) != len(values):
                        raise ValueError("uploaded trace disagrees with decisions")
                    for offset, (uploaded, recomputed) in enumerate(
                        zip(trace, values), start=1
                    ):
                        if (
                            isinstance(uploaded, bool)
                            or not isinstance(uploaded, (int, float))
                            or not math.isfinite(float(uploaded))
                            or not math.isclose(
                                float(uploaded), recomputed,
                                rel_tol=1e-9, abs_tol=1e-9,
                            )
                        ):
                            raise ValueError(
                                f"uploaded trace value {offset} disagrees"
                            )
                _validate_uploaded_kl(event, "trajectory_kl_episode", total)
                _validate_uploaded_kl(
                    event, "mean_local_policy_kl", total / len(values)
                )
            kl_history.append({
                "episode": episode,
                "trajectory_kl_episode": total,
                "mean_local_policy_kl": (
                    total / len(values) if total is not None else None
                ),
                "decision_steps": decision_steps,
                "status": status,
                "epsilon": event.get("epsilon"),
                "direction": event.get("direction"),
                "estimand": event.get("estimand"),
            })
        elif event_type in {"act_evaluation", "evaluation", "benchmark_evaluation"}:
            score = next((event.get(key) for key in (
                "score", "benchmark_score", "evo_score"
            ) if event.get(key) is not None), None)
            evaluation_points.append({
                "coding_agent_act": event.get("coding_agent_act"),
                "episode": event.get("episode"),
                "env_step": event.get("env_step"),
                "token": event.get("token"),
                "time_s": event.get("time_s"),
                "score": score,
            })
        elif event_type == "benchmark_game_result":
            raise ValueError("benchmark results must be validated in summary.json")

    if evaluation_status == "complete" and (
        not kl_history
        or any(point["status"] != "complete" for point in kl_history)
    ):
        raise ValueError(
            "complete evaluation requires nonempty, all-complete strict KL evidence"
        )

    if evaluation_status != "complete" and manifest_display["authoritative_ready"]:
        manifest_display["authoritative_ready"] = False
        manifest_display["randomness_status"] = "incomplete"

    axis_names = {
        "coding_agent_act": "auc_coding_agent_act",
        "episode": "auc_episode",
        "env_step": "auc_env_step",
        "token": "auc_token",
        "time_s": "auc_time_s",
    }
    auc = {}
    for axis, output_name in axis_names.items():
        if output_name not in auc:
            points = [(point.get(axis), point.get("score")) for point in evaluation_points]
            if any(x is not None for x, _score in points):
                auc[output_name] = _trapezoid_auc(points)

    raw_score = summary.get("raw_score")
    evo_score = summary.get("evo_score", summary.get("benchmark_score"))
    gain = summary.get("gain")
    if gain is None and raw_score is not None and evo_score is not None:
        gain = float(evo_score) - float(raw_score)
    derived = {
        "benchmark_score": summary.get("benchmark_score", evo_score),
        "raw_score": raw_score,
        "evo_score": evo_score,
        "gain": gain,
        "evaluation_status": evaluation_status,
        "benchmark_version": summary.get("benchmark_version"),
        "budget": summary.get("budget", {}),
        "auc": auc,
        "kl_history": kl_history,
        "population": population,
        "benchmark_results": benchmark_results,
        "case_coverage": case_coverage,
    }
    derived.update(manifest_display)
    return derived

def load_run(data_dir: Path, entry: dict) -> RunData:
    if not isinstance(entry, dict):
        raise ValueError("registry entry must be an object")
    required_entry_fields = ("run_id", "game", "agent", "path")
    missing_entry_fields = [
        field for field in required_entry_fields
        if not isinstance(entry.get(field), str) or not entry[field]
    ]
    if missing_entry_fields:
        raise ValueError(
            f"registry entry has invalid required field {missing_entry_fields[0]}"
        )
    rp = data_dir / entry["path"]
    rs, rm = {}, {}
    sj = rp / "summary.json"
    if sj.exists():
        try:
            rs = _strict_json_loads(sj.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"invalid summary.json in {rp}: {exc}") from exc
        if not isinstance(rs, dict):
            raise ValueError(f"summary.json in {rp} must be an object")
    rt = rp / "run.toml"
    if rt.exists():
        try:
            rm = tomllib.loads(rt.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"invalid run.toml in {rp}: {exc}") from exc
    events = _load_events(rp / "events.jsonl")
    research_manifest, manifest_sha256 = (
        _load_research_manifest(rp)
        if entry["game"] == "24_miracle"
        else (None, None)
    )
    return RunData(
        run_id=entry["run_id"], game=entry["game"], agent=entry["agent"],
        type=entry.get("type","eval"), path=entry["path"],
        created=entry.get("created",""), git_commit=entry.get("git_commit",""),
        metrics=entry.get("summary",{}), raw_summary=rs, raw_metadata=rm,
        research=_derive_research(
            entry["game"],
            rs,
            events,
            research_manifest,
            manifest_sha256,
        ),
    )

def load_compare(data_dir: Path) -> dict:
    p = data_dir / "reports" / "compare.toml"
    return tomllib.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

def group_by_game(runs: list) -> dict[str, GameData]:
    gs: dict = {}
    for r in runs:
        if r.game not in gs: gs[r.game] = GameData(name=r.game)
        gd = gs[r.game]
        if r.agent not in gd.agents: gd.agents.append(r.agent)
        gd.runs.append(r)
    return gs

# =============================================================================
# Helpers
# =============================================================================

def _fmt_num(v, prec=1):
    if v is None: return "-"
    if isinstance(v, float): return f"{v:.{prec}f}"
    return str(v)

def _elo_color(elo):
    if elo is None: return "var(--text-dim)"
    if elo >= 1600: return "var(--success)"
    if elo >= 1400: return "var(--accent)"
    if elo >= 1200: return "var(--warning)"
    return "var(--danger)"

CHARTS_JS = r"""// AgentBench charts.js — Chart.js 4.x
(function(){'use strict';
var C=['#5B8DEF','#E8A838','#4ABF8A','#A078E8','#E85D75','#38B2C8','#F0A060','#78C870'];
function rc(i){return C[i%C.length]}
function ad(){return{grid:{color:'#252738'},ticks:{color:'#5D5F6D',font:{size:11}}}}
function td(){return{backgroundColor:'#1C1E2C',titleColor:'#E8E9ED',bodyColor:'#9698A5',borderColor:'#32354A',borderWidth:1,padding:12,cornerRadius:6}}
window.AgentBench=window.AgentBench||{};
window.AgentBench.lineChart=function(id,labels,datasets,extra){
  var ctx=document.getElementById(id).getContext('2d');
  var ds=datasets.map(function(d,i){var c=d.color||rc(i);return{label:d.label,data:d.data,borderColor:c,backgroundColor:c+'18',borderWidth:2,pointRadius:2,pointHoverRadius:5,tension:0.3,fill:false,spanGaps:d.spanGaps===undefined?true:d.spanGaps}});
  var opts={responsive:true,maintainAspectRatio:false,animation:{duration:400},plugins:{legend:{position:'bottom',labels:{color:'#9698A5',usePointStyle:true,padding:16,font:{size:12}}},tooltip:td()},scales:{x:ad(),y:ad()},interaction:{intersect:false,mode:'index'}};
  if(extra)Object.assign(opts,extra);new Chart(ctx,{type:'line',data:{labels:labels,datasets:ds},options:opts});
};
window.AgentBench.h2hHeatmap=function(id,labels,matrix){
  var container=document.getElementById(id);
  var canvas=document.createElement('canvas');container.appendChild(canvas);
  var n=labels.length,size=Math.min(600,container.clientWidth||400);
  canvas.width=size+60;canvas.height=size+60;
  var ctx=canvas.getContext('2d'),pad=50,cell=(size-pad)/n;
  ctx.fillStyle='#0D0E17';ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.font='11px -apple-system,sans-serif';ctx.fillStyle='#9698A5';ctx.textAlign='right';
  for(var i=0;i<n;i++){ctx.fillText(labels[i],pad-6,pad+i*cell+cell/2+4)}
  ctx.save();ctx.translate(pad,pad);
  for(var i=0;i<n;i++){ctx.save();ctx.translate(i*cell+cell/2,(n+0.3)*cell);ctx.rotate(-Math.PI/4);ctx.textAlign='right';ctx.fillStyle='#9698A5';ctx.fillText(labels[i],0,0);ctx.restore()}
  for(var i=0;i<n;i++){for(var j=0;j<n;j++){var v=matrix[i][j],r=Math.floor(v>=0.5?91+164*(v-0.5)*2:232-141*(0.5-v)*2),g=Math.floor(v>=0.5?141+50*(v-0.5)*2:168-27*(0.5-v)*2),b=Math.floor(v>=0.5?239-165*(v-0.5)*2:117-117*(0.5-v)*2);ctx.fillStyle='rgb('+r+','+g+','+b+')';ctx.fillRect(j*cell+1,i*cell+1,cell-2,cell-2);ctx.fillStyle='#E8E9ED';ctx.font='10px monospace';ctx.textAlign='center';ctx.fillText((v*100).toFixed(0)+'%',j*cell+cell/2,i*cell+cell/2+4)}}ctx.restore();
};
window.AgentBench.barChart=function(id,labels,datasets,extra){
  var ctx=document.getElementById(id).getContext('2d');
  var ds=datasets.map(function(d,i){var c=d.color||rc(i);return{label:d.label,data:d.data,backgroundColor:d.backgroundColor||c+'99',borderColor:c,borderWidth:1,borderRadius:4}});
  var opts={responsive:true,maintainAspectRatio:false,animation:{duration:400},plugins:{legend:{position:'bottom',labels:{color:'#9698A5',usePointStyle:true,padding:16,font:{size:12}}},tooltip:td()},scales:{x:ad(),y:ad()}};
  if(extra)Object.assign(opts,extra);new Chart(ctx,{type:'bar',data:{labels:labels,datasets:ds},options:opts});
};
window.AgentBench.scatterChart=function(id,datasets,extra){
  var ctx=document.getElementById(id).getContext('2d');
  var ds=datasets.map(function(d,i){var c=d.color||rc(i);return{label:d.label,data:d.data,backgroundColor:c+'99',borderColor:c,borderWidth:1,pointRadius:6,pointHoverRadius:8}});
  var opts={responsive:true,maintainAspectRatio:false,animation:{duration:400},plugins:{legend:{position:'bottom',labels:{color:'#9698A5',usePointStyle:true,padding:16}},tooltip:td()},scales:{x:ad(),y:ad()}};
  if(extra)Object.assign(opts,extra);new Chart(ctx,{type:'scatter',data:{datasets:ds},options:opts});
};
})();
"""

# =============================================================================
# Build
# =============================================================================

def build_site(data_dir, output, template_dir=None):
    if jinja2 is None:
        raise ImportError("jinja2 required: pip install jinja2")

    dp = Path(data_dir); op = Path(output)
    td = Path(template_dir) if template_dir else Path(__file__).resolve().parent / "templates"
    if not td.is_dir():
        print(f"Template dir not found: {td}", file=sys.stderr); return

    registry = load_registry(dp)
    runs = [load_run(dp, entry) for entry in registry]
    games = group_by_game(runs)
    compare = load_compare(dp)

    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(td)), autoescape=jinja2.select_autoescape(["html","xml"]))
    env.globals["fmt_num"] = _fmt_num
    env.globals["elo_color"] = _elo_color
    env.globals["tojson"] = lambda o: json.dumps(o, ensure_ascii=False)

    op.mkdir(parents=True, exist_ok=True)
    (op / "assets").mkdir(exist_ok=True)
    (op / "assets" / "charts.js").write_text(CHARTS_JS, encoding="utf-8")

    gt = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sr = sorted(runs, key=lambda r: r.created, reverse=True)

    def render(tpl, fname, depth=0, **kw):
        t = env.get_template(tpl)
        (op / fname).write_text(t.render(page=tpl.replace(".html",""), depth=depth,
            gen_time=gt, runs=sr, games=games, compare=compare, **kw), encoding="utf-8")

    render("index.html", "index.html")
    for gn, gd in sorted(games.items()):
        gdir = op / gn; gdir.mkdir(exist_ok=True)
        render("game.html", f"{gn}/index.html", depth=1, game=gd, game_runs=gd.runs)
        for an in sorted(gd.agents):
            adir = gdir / an; adir.mkdir(exist_ok=True)
            ar = [r for r in gd.runs if r.agent == an]
            render("agent.html", f"{gn}/{an}/index.html", depth=2, game=gd, agent=an, agent_runs=sorted(ar, key=lambda r: r.created))
    render("compare.html", "compare.html")

    dj = {"runs": [{"run_id":r.run_id,"game":r.game,"agent":r.agent,"type":r.type,"created":r.created,"git_commit":r.git_commit,"metrics":r.metrics,"elo_history":r.elo_history,"h2h":r.h2h,"research":r.research} for r in runs],
          "games": {n:{"agents":g.agents,"run_count":len(g.runs)} for n,g in games.items()},
          "compare": compare}
    (op / "data.json").write_text(
        json.dumps(dj, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Built: {len(runs)} runs, {len(games)} games -> {op}", file=sys.stderr)

def main():
    p = argparse.ArgumentParser(description="Build static HTML report site")
    p.add_argument("--data-dir", default="."); p.add_argument("--output", default="./_site")
    p.add_argument("--templates", default=None)
    args = p.parse_args()
    build_site(args.data_dir, args.output, args.templates)

if __name__ == "__main__":
    main()
