#!/usr/bin/env python3
"""Build a static research report from AgentBench run data.

The builder keeps ``summary.json`` as a convenient derived snapshot while
reading ``events.jsonl`` when available.  Unknown event types and malformed
individual lines are ignored so older and newer providers can share the CI
page without changing the raw data contract.
"""

import argparse
import hashlib
import json
import math
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from markupsafe import Markup

try:
    import jinja2
except ImportError:
    jinja2 = None


@dataclass
class RunData:
    run_id: str
    game: str
    agent: str
    type: str
    path: str
    created: str = ""
    git_commit: str = ""
    metrics: dict = field(default_factory=dict)
    raw_summary: dict = field(default_factory=dict)
    raw_metadata: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    research: dict = field(init=False)

    def __post_init__(self):
        self.research = derive_research(self.raw_summary, self.metrics, self.events)

    def _metric(self, key: str):
        value = self.metrics.get(key)
        return value if value is not None else self.raw_summary.get(key)

    @property
    def best_elo(self): return self._metric("best_elo")
    @property
    def final_elo(self): return self._metric("final_elo")
    @property
    def wall_hours(self): return self._metric("wall_hours")
    @property
    def total_steps(self): return self._metric("total_steps")
    @property
    def win_rate(self): return self._metric("win_rate")
    @property
    def benchmark_score(self): return self.research["benchmark_score"]
    @property
    def raw_score(self): return self.research["raw_score"]
    @property
    def evo_score(self): return self.research["evo_score"]
    @property
    def gain(self): return self.research["gain"]
    @property
    def evaluation_status(self): return self.research["evaluation_status"]
    @property
    def elo_history(self): return self.raw_summary.get("elo_history", [])
    @property
    def h2h(self): return self.raw_summary.get("h2h", {})


@dataclass
class GameData:
    name: str
    agents: list = field(default_factory=list)
    runs: list = field(default_factory=list)


def _first(mapping: dict, *keys):
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return None


def _reject_json_constant(value: str):
    raise ValueError(f"non-standard JSON constant: {value}")


def _strict_json_loads(text: str):
    return json.loads(text, parse_constant=_reject_json_constant)


def _event_type(event: dict) -> str:
    value = event.get("event_type", event.get("event"))
    return value if isinstance(value, str) else ""


def _safe_identifier(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float) and math.isfinite(value):
        return str(value)
    return None


def _json_safe(value: Any):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
            if isinstance(key, (str, int, float, bool))
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _input_file(root: Path, run_path: Path, filename: str) -> Path:
    """Return a run input only when the file target stays inside data_dir."""
    root = root.resolve()
    path = run_path / filename
    if path.is_symlink():
        raise ValueError(f"symlinked run input is not allowed: {filename}")
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"run input escapes data root: {filename}") from exc
    return path


def _load_events(run_path: Path, data_root: Path | None = None) -> list[dict]:
    event_path = _input_file(
        data_root or run_path,
        run_path,
        "events.jsonl",
    )
    if not event_path.exists():
        return []
    events = []
    try:
        lines = event_path.read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            record = _strict_json_loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(record, dict):
            events.append(record)
    return events


KNOWN_EVENT_TYPES = {
    "log", "episode", "step", "act", "coding_agent_act", "act_evaluation",
    "benchmark_game_result", "benchmark_evaluation", "evaluation", "budget",
    "policy_kl_trace", "occupancy", "elo", "h2h", "resource", "provider_event",
    "provider_invocation",
}


def _strict_nonnegative_number(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < 0.0:
        return None
    return number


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


def _strict_optional_nonnegative(value: Any) -> float | int | None:
    number = _strict_finite_number(value)
    if number is None or number < 0:
        return None
    return number


def _strict_score(value: Any) -> float | int | None:
    number = _strict_finite_number(value)
    if number is None or not 0.0 <= float(number) <= 1.0:
        return None
    return number


def _stable_unique(values: list[Any]) -> list[Any]:
    result = []
    seen = set()
    for value in values:
        marker = (type(value).__name__, str(value))
        if value is not None and marker not in seen:
            seen.add(marker)
            result.append(value)
    return result


def _event_quality(run_path: Path, data_root: Path | None = None) -> dict:
    """Count malformed/unknown records without hiding the usable records."""
    path = _input_file(
        data_root or run_path,
        run_path,
        "events.jsonl",
    )
    report = {
        "total_lines": 0,
        "valid_events": 0,
        "malformed_lines": 0,
        "invalid_events": 0,
        "unknown_event_types": 0,
        "duplicate_event_ids": 0,
        "missing_event_ids": 0,
        "missing_run_ids": 0,
        "warnings": [],
    }
    if not path.exists():
        return report
    seen = set()
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        report["warnings"].append(f"cannot read events: {exc}")
        return report
    for number, line in enumerate(lines, start=1):
        report["total_lines"] += 1
        try:
            event = _strict_json_loads(line)
        except (TypeError, ValueError):
            report["malformed_lines"] += 1
            report["warnings"].append(f"line {number}: malformed JSON")
            continue
        if not isinstance(event, dict):
            report["invalid_events"] += 1
            report["warnings"].append(f"line {number}: event is not an object")
            continue
        report["valid_events"] += 1
        event_id = event.get("event_id")
        if not event_id:
            report["missing_event_ids"] += 1
            report["warnings"].append(f"line {number}: missing event_id")
        elif str(event_id) in seen:
            report["duplicate_event_ids"] += 1
            report["warnings"].append(f"line {number}: duplicate event_id {event_id}")
        else:
            seen.add(str(event_id))
        if not event.get("run_id"):
            report["missing_run_ids"] += 1
            report["warnings"].append(f"line {number}: missing run_id")
        event_type = _event_type(event)
        if event_type not in KNOWN_EVENT_TYPES:
            report["unknown_event_types"] += 1
            report["warnings"].append(f"line {number}: unknown event_type {event_type!r}")
    return report


def _normalise_score_history(raw_history: Any) -> list[dict]:
    if not isinstance(raw_history, list):
        return []
    normalised = []
    for index, item in enumerate(raw_history, start=1):
        if isinstance(item, dict):
            score = _strict_score(
                _first(item, "score", "benchmark_score", "evo_score", "y")
            )
            raw = _strict_score(
                _first(item, "raw", "raw_score", "performance_raw")
            )
            evo = _strict_score(
                _first(item, "evo", "evo_score", "benchmark_score", "score", "y")
            )
            gain = _strict_finite_number(
                _first(item, "gain", "performance_gain")
            )
            if gain is None and raw is not None and evo is not None:
                gain = float(evo) - float(raw)
            x = _strict_optional_nonnegative(
                _first(item, "x", "coding_agent_act", "act", "step")
            )
            status_value = _safe_identifier(
                item.get(
                    "evaluation_status",
                    "complete" if score is not None else "unknown",
                )
            )
            point = {
                "event_index": index,
                "x": x,
                "act_id": _safe_identifier(item.get("act_id")),
                "coding_agent_act": _strict_optional_nonnegative(
                    item.get("coding_agent_act")
                ),
                "episode": _strict_optional_nonnegative(item.get("episode")),
                "env_step": _strict_optional_nonnegative(item.get("env_step")),
                "token": _strict_optional_nonnegative(item.get("token")),
                "time_s": _strict_optional_nonnegative(item.get("time_s")),
                "score": score,
                "raw": raw,
                "evo": evo,
                "gain": gain,
                "status": status_value or (
                    "complete" if score is not None else "incomplete"
                ),
            }
        elif isinstance(item, (int, float)):
            score = _strict_score(item)
            point = {
                "event_index": index,
                "x": None,
                "act_id": None,
                "coding_agent_act": None,
                "episode": None,
                "env_step": None,
                "token": None,
                "time_s": None,
                "score": score,
                "raw": None,
                "evo": score,
                "gain": None,
                "status": "complete" if score is not None else "unknown",
            }
        elif item is None:
            normalised.append({
                "event_index": index,
                "x": None,
                "act_id": None,
                "coding_agent_act": None,
                "episode": None,
                "env_step": None,
                "token": None,
                "time_s": None,
                "score": None,
                "raw": None,
                "evo": None,
                "gain": None,
                "status": "incomplete",
            })
            continue
        else:
            continue
        if score is not None or point["status"] in {"incomplete", "failed"}:
            normalised.append(point)
    return normalised


def _score_point(
    event: dict,
    event_index: int,
    mapped_act: int | None,
) -> tuple[dict | None, bool]:
    raw_value = _first(event, "raw_score", "performance_raw", "raw")
    evo_value = _first(
        event,
        "evo_score",
        "benchmark_score",
        "score",
        "evaluation_win_rate",
        "evo",
    )
    gain_value = _first(event, "gain", "performance_gain")
    raw = _strict_score(raw_value)
    evo = _strict_score(evo_value)
    gain = _strict_finite_number(gain_value)
    invalid = (
        (raw_value is not None and raw is None)
        or (evo_value is not None and evo is None)
        or (gain_value is not None and gain is None)
    )
    if (
        gain is not None
        and raw is not None
        and evo is not None
        and not math.isclose(
            float(gain),
            float(evo) - float(raw),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        invalid = True
    if invalid:
        return None, True
    if gain is None and raw is not None and evo is not None:
        gain = float(evo) - float(raw)
    coding_agent_act = _strict_optional_nonnegative(
        event.get("coding_agent_act", mapped_act)
    )
    status_value = event.get("evaluation_status")
    status = (
        status_value
        if isinstance(status_value, str)
        else ("complete" if evo is not None else "unknown")
    )
    return {
        "event_index": event_index,
        "x": coding_agent_act,
        "act_id": _safe_identifier(event.get("act_id")),
        "coding_agent_act": coding_agent_act,
        "episode": _strict_optional_nonnegative(event.get("episode")),
        "env_step": _strict_optional_nonnegative(event.get("env_step")),
        "token": _strict_optional_nonnegative(event.get("token")),
        "time_s": _strict_optional_nonnegative(event.get("time_s")),
        "score": evo,
        "raw": raw,
        "evo": evo,
        "gain": gain,
        "status": status,
    }, False


def _epsilon_regularized_kl(
    new: list[float],
    old: list[float],
    epsilon: float,
) -> float:
    support_size = len(new)
    uniform = 1.0 / support_size
    regularized_new = [
        (1.0 - epsilon) * value + epsilon * uniform for value in new
    ]
    regularized_old = [
        (1.0 - epsilon) * value + epsilon * uniform for value in old
    ]
    return sum(
        new_value * math.log(new_value / old_value)
        for new_value, old_value in zip(regularized_new, regularized_old)
        if new_value > 0.0
    )


def _normalise_kl_decision(
    decision: Any,
    expected_kl: float,
    index: int,
    epsilon: float | None = None,
    verify_distribution_kl: bool = False,
) -> dict | None:
    if not isinstance(decision, dict):
        return None
    local_kl = _strict_nonnegative_number(decision.get("local_policy_kl"))
    if (
        local_kl is None
        or not math.isclose(
            local_kl,
            expected_kl,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        return None

    actions = decision.get("legal_action_ids")
    old = decision.get("old_probabilities")
    new = decision.get("new_probabilities")
    probability_evidence = any(value is not None for value in (actions, old, new))
    if probability_evidence:
        action_values = (
            [_safe_identifier(action) for action in actions]
            if isinstance(actions, list)
            else []
        )
        if (
            not isinstance(actions, list)
            or not actions
            or any(action is None for action in action_values)
            or len(set(action_values)) != len(action_values)
            or not isinstance(old, list)
            or not isinstance(new, list)
            or len(old) != len(actions)
            or len(new) != len(actions)
        ):
            return None
        old_values = [_strict_nonnegative_number(value) for value in old]
        new_values = [_strict_nonnegative_number(value) for value in new]
        if (
            any(value is None or value > 1.0 for value in old_values + new_values)
            or not math.isclose(
                sum(old_values),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            or not math.isclose(
                sum(new_values),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        ):
            return None
        selected_action = _safe_identifier(decision.get("selected_action_id"))
        if (
            selected_action is None
            or selected_action not in set(action_values)
        ):
            return None
        if (
            verify_distribution_kl
            and epsilon is not None
            and not math.isclose(
                _epsilon_regularized_kl(new_values, old_values, epsilon),
                local_kl,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        ):
            return None
        actions = action_values
    else:
        actions = []
        old_values = None
        new_values = None
        selected_action = _safe_identifier(decision.get("selected_action_id"))

    errors = decision.get("errors", decision.get("error"))
    if isinstance(errors, list):
        error_value = errors
    elif errors is None:
        error_value = []
    else:
        error_value = [str(errors)]
    return {
        "decision_index": index,
        "decision_step": _strict_optional_nonnegative(
            decision.get("decision_step")
        ),
        "local_policy_kl": local_kl,
        "selected_action_id": selected_action,
        "legal_action_ids": actions,
        "old_probabilities": old_values,
        "new_probabilities": new_values,
        "context_ref": _safe_identifier(decision.get("context_ref")),
        "context": _json_safe(decision.get("context")),
        "action_schema_version": _safe_identifier(
            decision.get("action_schema_version")
        ),
        "support_id": _safe_identifier(decision.get("support_id")),
        "errors": error_value,
    }


def _trapezoid_auc(
    points: list[dict],
    axis: str = "coding_agent_act",
) -> float | None:
    """Integrate complete score points on one explicit budget axis."""
    total = 0.0
    previous = None
    complete_points = 0
    ordered = sorted(
        (point for point in points if point.get(axis) is not None),
        key=lambda point: (
            float(point[axis]),
            point.get("event_index", 0),
        ),
    )
    for point in ordered:
        score = point.get("score")
        x = point.get(axis)
        if score is None or x is None:
            previous = None
            continue
        current = (float(x), float(score))
        complete_points += 1
        if previous is not None:
            dx = current[0] - previous[0]
            total += dx * (current[1] + previous[1]) / 2.0
        previous = current
    return total if complete_points else None


def _multi_axis_auc(points: list[dict]) -> dict[str, float | None]:
    axes = {
        "coding_agent_act": "auc_coding_agent_act",
        "episode": "auc_episode",
        "env_step": "auc_env_step",
        "token": "auc_token",
        "time_s": "auc_time_s",
    }
    result = {}
    for axis, name in axes.items():
        total = 0.0
        previous = None
        complete = 0
        ordered = sorted(
            (point for point in points if point.get(axis) is not None),
            key=lambda point: (
                float(point[axis]),
                point.get("event_index", 0),
            ),
        )
        for point in ordered:
            x = point.get(axis)
            score = point.get("score")
            if x is None or score is None:
                previous = None
                continue
            current = (float(x), float(score))
            complete += 1
            if previous is not None:
                dx = current[0] - previous[0]
                total += dx * (current[1] + previous[1]) / 2.0
            previous = current
        result[name] = total if complete else None
    result["auc_time"] = result["auc_time_s"]
    return result


def derive_research(summary: dict, metrics: dict, events: list[dict]) -> dict:
    """Derive chart-ready fields without replacing raw summary or events."""
    def metric(*keys):
        return _first(summary, *keys) if _first(summary, *keys) is not None else _first(metrics, *keys)

    budget = summary.get("budget")
    if not isinstance(budget, dict):
        budget = metrics.get("budget") if isinstance(metrics.get("budget"), dict) else {}
    budget = dict(budget)
    quality = {
        "invalid_score_events": 0,
        "invalid_policy_kl_events": 0,
        "incomplete_policy_kl_events": 0,
        "invalid_coding_agent_events": 0,
        "invalid_resource_events": 0,
        "invalid_benchmark_results": 0,
        "invalid_budget_fields": 0,
        "warnings": [],
    }
    budget_terms = (
        "episode", "step", "token", "time", "act", "read",
    )
    for key, value in list(budget.items()):
        if not isinstance(key, str) or not any(
            term in key.lower() for term in budget_terms
        ):
            continue
        normalised = _strict_optional_nonnegative(value)
        if value is not None and normalised is None:
            quality["invalid_budget_fields"] = quality.get(
                "invalid_budget_fields",
                0,
            ) + 1
            quality["warnings"].append(
                f"budget field {key} is not a finite non-negative number"
            )
        budget[key] = normalised

    act_order = {}
    act_count = 0
    for event in events:
        if _event_type(event) != "coding_agent_act":
            continue
        act_id = _safe_identifier(event.get("act_id"))
        if event.get("act_id") is not None and act_id is None:
            quality["invalid_coding_agent_events"] += 1
            quality["warnings"].append("coding_agent_act has invalid act_id")
            continue
        if act_id is not None and act_id not in act_order:
            act_count += 1
            act_order[act_id] = act_count

    score_history = []
    auc_points = []
    score_events_observed = False
    for event_index, event in enumerate(events, start=1):
        event_type = _event_type(event)
        if event_type not in {"act_evaluation", "benchmark_evaluation", "evaluation"}:
            continue
        score_events_observed = True
        act_id = _safe_identifier(event.get("act_id"))
        point, invalid = _score_point(
            event,
            event_index,
            act_order.get(act_id),
        )
        if invalid:
            quality["invalid_score_events"] += 1
            quality["warnings"].append(
                f"score event {event_index} has invalid domain or gain"
            )
            continue
        if point["score"] is None:
            if point["status"] in ("incomplete", "failed"):
                score_history.append(point)
                auc_points.append(point)
            continue
        score_history.append(point)
        auc_points.append(point)
    if not score_events_observed:
        raw_score_history = _first(
            summary,
            "score_history",
            "benchmark_history",
        )
        if raw_score_history is None:
            raw_score_history = _first(
                metrics,
                "score_history",
                "benchmark_history",
            )
        score_history = _normalise_score_history(
            raw_score_history
        )
        auc_points = list(score_history)
    if score_events_observed or score_history:
        auc_coding_agent_act = _trapezoid_auc(score_history)
    else:
        auc_coding_agent_act = _strict_finite_number(
            metric("auc_coding_agent_act")
        )

    ig_history = []
    for index, event in enumerate(events, start=1):
        if _event_type(event) != "policy_kl_trace":
            continue
        trace = event.get("trace")
        values = []
        valid_trace = isinstance(trace, list) and bool(trace)
        if valid_trace:
            for value in trace:
                number = _strict_nonnegative_number(value)
                if number is None:
                    valid_trace = False
                    break
                values.append(number)
        steps = event.get(
            "decision_steps",
            len(trace) if isinstance(trace, list) else None,
        )
        steps_present = "decision_steps" in event
        aligned = (
            isinstance(steps, int)
            and not isinstance(steps, bool)
            and isinstance(trace, list)
            and steps == len(trace)
        )
        decisions = event.get("decisions")
        decisions_present = "decisions" in event
        normalised_decisions = []
        epsilon = _strict_finite_number(event.get("epsilon"))
        probability_evidence = (
            isinstance(decisions, list)
            and any(
                isinstance(decision, dict)
                and any(
                    key in decision
                    for key in (
                        "legal_action_ids",
                        "old_probabilities",
                        "new_probabilities",
                    )
                )
                for decision in decisions
            )
        )
        canonical_metadata_claimed = any(
            key in event
            for key in (
                "estimand",
                "direction",
                "log_base",
                "epsilon",
                "rollout_source",
            )
        )
        canonical_metadata_valid = (
            isinstance(event.get("estimand"), str)
            and bool(event.get("estimand"))
            and event.get("direction") == "new||old"
            and event.get("log_base") == "e"
            and event.get("rollout_source") == "new_policy"
            and epsilon is not None
            and 0.0 < float(epsilon) < 1.0
        )
        canonical_required = (
            probability_evidence or canonical_metadata_claimed
        )
        metadata_invalid = canonical_required and not canonical_metadata_valid
        verify_distribution_kl = (
            canonical_metadata_valid and probability_evidence
        )
        if decisions_present:
            aligned = (
                aligned
                and steps_present
                and isinstance(decisions, list)
                and len(decisions) == len(trace)
            )
            if aligned:
                for decision_index, (decision, value) in enumerate(
                    zip(decisions, values),
                    start=1,
                ):
                    normalised = _normalise_kl_decision(
                        decision,
                        value,
                        decision_index,
                        float(epsilon) if verify_distribution_kl else None,
                        verify_distribution_kl,
                    )
                    if normalised is None:
                        aligned = False
                        break
                    normalised_decisions.append(normalised)
        if metadata_invalid:
            aligned = False
        declared_status_value = event.get(
            "measurement_status",
            event.get("status"),
        )
        declared_status = (
            declared_status_value
            if isinstance(declared_status_value, str)
            else None
        )
        status_field_present = (
            "measurement_status" in event or "status" in event
        )
        if status_field_present and declared_status is None:
            status_allows_complete = False
        elif decisions_present:
            status_allows_complete = declared_status == "complete"
        else:
            status_allows_complete = declared_status in (None, "complete")
        complete = (
            valid_trace
            and aligned
            and status_allows_complete
        )
        if not complete:
            if declared_status == "incomplete" and not metadata_invalid:
                quality["incomplete_policy_kl_events"] += 1
            else:
                quality["invalid_policy_kl_events"] += 1
            quality["warnings"].append(
                f"policy_kl_trace episode {event.get('episode', index)!r} is incomplete or invalid"
            )
        trajectory_kl_episode = sum(values) if complete else None
        if (
            trajectory_kl_episode is not None
            and not math.isfinite(trajectory_kl_episode)
        ):
            complete = False
            trajectory_kl_episode = None
            quality["invalid_policy_kl_events"] += 1
            quality["warnings"].append(
                f"policy_kl_trace episode {event.get('episode', index)!r} overflowed"
            )
        if complete:
            display_status = "complete"
        elif (
            isinstance(declared_status, str)
            and declared_status
            and declared_status != "complete"
        ):
            display_status = declared_status
        else:
            display_status = "incomplete"
        mean_local_policy_kl = (
            trajectory_kl_episode / len(values)
            if trajectory_kl_episode is not None
            else None
        )
        metadata = event.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        opponent = _first(
            event,
            "opponent_name",
            "opponent",
        ) or _first(metadata, "opponent_name", "opponent")
        player = _first(
            event,
            "player_id",
            "agent_player_id",
        )
        if player is None:
            player = _first(metadata, "player_id", "agent_player_id")
        episode_value = _strict_optional_nonnegative(
            event.get("episode", index)
        )
        decision_steps_value = _strict_optional_nonnegative(steps)
        ig_history.append({
            "episode": episode_value,
            "trajectory_kl_episode": trajectory_kl_episode,
            "mean_local_policy_kl": mean_local_policy_kl,
            "ig": trajectory_kl_episode,
            "decision_steps": decision_steps_value,
            "status": display_status,
            "estimand": _safe_identifier(
                event.get("estimand", "legacy_unspecified")
            ) or "legacy_unspecified",
            "direction": _safe_identifier(event.get("direction")),
            "log_base": _safe_identifier(event.get("log_base")),
            "rollout_source": _safe_identifier(event.get("rollout_source")),
            "epsilon": _strict_finite_number(event.get("epsilon")),
            "kl_mode": (
                "canonical_new_policy"
                if canonical_metadata_valid
                else ("invalid_metadata" if metadata_invalid else "legacy_unspecified")
            ),
            "version_before": _safe_identifier(event.get("version_before")),
            "version_after": _safe_identifier(event.get("version_after")),
            "opponent_name": _safe_identifier(opponent),
            "seed": (
                event.get("seed")
                if event.get("seed") is not None
                else metadata.get("seed")
            ),
            "player_id": _safe_identifier(player),
            "errors": _json_safe(
                event.get("errors")
                if isinstance(event.get("errors"), list)
                else []
            ),
            "metadata": _json_safe(metadata),
            "decisions": normalised_decisions if complete else [],
        })

    ig_filters = {
        "episodes": _stable_unique(
            [point.get("episode") for point in ig_history]
        ),
        "opponents": _stable_unique(
            [point.get("opponent_name") for point in ig_history]
        ),
        "players": _stable_unique(
            [point.get("player_id") for point in ig_history]
        ),
        "statuses": _stable_unique(
            [point.get("status") for point in ig_history]
        ),
    }
    kl_modes = {point.get("kl_mode") for point in ig_history}
    if kl_modes == {"canonical_new_policy"}:
        trajectory_kl_mode = "canonical_new_policy"
    elif not kl_modes or kl_modes == {"legacy_unspecified"}:
        trajectory_kl_mode = "legacy_unspecified"
    else:
        trajectory_kl_mode = "mixed"

    occupancy_history = []
    for index, event in enumerate(events, start=1):
        if _event_type(event) != "occupancy":
            continue
        shift = _first(event, "occupancy_shift", "shift", "kl")
        state_ids = event.get("state_ids")
        occupancy_history.append({
            "episode": _strict_optional_nonnegative(
                event.get("episode", index)
            ),
            "shift": _strict_optional_nonnegative(shift),
            "state_count": _strict_optional_nonnegative(
                event.get(
                    "state_count",
                    len(state_ids) if isinstance(state_ids, list) else None,
                )
            ),
            "reference_state_count": _strict_optional_nonnegative(
                event.get("reference_state_count")
            ),
        })

    coding_agent_history = []
    observed_act = 0
    for event_index, event in enumerate(events, start=1):
        if _event_type(event) != "coding_agent_act":
            continue
        act_id = _safe_identifier(event.get("act_id"))
        if event.get("act_id") is not None and act_id is None:
            continue
        observed_act += 1
        numeric_fields = {
            "coding_agent_act": event.get(
                "coding_agent_act",
                observed_act,
            ),
            "tool_call_count": event.get("tool_call_count"),
            "prompt_tokens": event.get("prompt_tokens"),
            "completion_tokens": event.get("completion_tokens"),
            "total_tokens": event.get("total_tokens"),
            "elapsed_time_s": event.get("elapsed_time_s"),
        }
        normalised_fields = {
            key: _strict_optional_nonnegative(value)
            for key, value in numeric_fields.items()
        }
        invalid_fields = [
            key
            for key, value in numeric_fields.items()
            if value is not None and normalised_fields[key] is None
        ]
        if invalid_fields:
            quality["invalid_coding_agent_events"] += 1
            quality["warnings"].append(
                f"coding_agent_act event {event_index} has invalid "
                + ", ".join(invalid_fields)
            )
        coding_agent_history.append({
            "event_index": event_index,
            "coding_agent_act": normalised_fields["coding_agent_act"],
            "act_id": act_id,
            "provider": _safe_identifier(event.get("provider")),
            "status": _safe_identifier(event.get("status")),
            "version_before": _safe_identifier(event.get("version_before")),
            "version_after": _safe_identifier(event.get("version_after")),
            "changed_files": (
                event.get("changed_files")
                if isinstance(event.get("changed_files"), list)
                else []
            ),
            "tool_call_count": normalised_fields["tool_call_count"],
            "prompt_tokens": normalised_fields["prompt_tokens"],
            "completion_tokens": normalised_fields["completion_tokens"],
            "total_tokens": normalised_fields["total_tokens"],
            "token_accuracy": _safe_identifier(event.get("token_accuracy")),
            "elapsed_time_s": normalised_fields["elapsed_time_s"],
            "started_at": _safe_identifier(event.get("started_at")),
            "finished_at": _safe_identifier(event.get("finished_at")),
            "raw_output_ref": _safe_identifier(event.get("raw_output_ref")),
            "error": _safe_identifier(event.get("error")),
        })

    resource_events = [
        (event_index, event)
        for event_index, event in enumerate(events, start=1)
        if _event_type(event) == "resource"
    ]
    first_timestamp = next(
        (
            float(timestamp)
            for _, event in resource_events
            for timestamp in [_strict_finite_number(event.get("timestamp"))]
            if timestamp is not None
        ),
        None,
    )
    resource_history = []
    for event_index, event in resource_events:
        timestamp = _strict_finite_number(event.get("timestamp"))
        explicit_time = _strict_optional_nonnegative(
            _first(event, "time_s", "wall_time_s")
        )
        if explicit_time is not None:
            time_s = explicit_time
        elif timestamp is not None and first_timestamp is not None:
            time_s = float(timestamp) - first_timestamp
        else:
            time_s = None
        raw_resource_fields = {
            "cpu_percent": _first(event, "cpu_percent", "cpu_pct"),
            "rss_mb": event.get("rss_mb"),
            "vms_mb": event.get("vms_mb"),
            "gpu_util": event.get("gpu_util"),
            "gpu_mem_mb": event.get("gpu_mem_mb"),
        }
        resource_fields = {
            key: _strict_optional_nonnegative(value)
            for key, value in raw_resource_fields.items()
        }
        invalid_fields = [
            key
            for key, value in raw_resource_fields.items()
            if value is not None and resource_fields[key] is None
        ]
        raw_time = _first(event, "time_s", "wall_time_s")
        if raw_time is not None and explicit_time is None:
            invalid_fields.append("time_s")
        if event.get("timestamp") is not None and timestamp is None:
            invalid_fields.append("timestamp")
        if time_s is not None and time_s < 0:
            invalid_fields.append("derived time_s")
            time_s = None
        if invalid_fields:
            quality["invalid_resource_events"] += 1
            quality["warnings"].append(
                f"resource event {event_index} has invalid "
                + ", ".join(invalid_fields)
            )
        resource_history.append({
            "event_index": event_index,
            "timestamp": timestamp,
            "time_s": time_s,
            **resource_fields,
        })

    event_counts = Counter(_event_type(event) or "invalid" for event in events)
    benchmark_score = _strict_score(metric("benchmark_score", "evo_score"))
    raw_score = _strict_score(metric("raw_score", "performance_raw"))
    evo_score = _strict_score(
        metric("evo_score", "performance_evo", "benchmark_score")
    )
    gain = _strict_finite_number(metric("gain", "performance_gain"))
    if (
        gain is not None
        and raw_score is not None
        and evo_score is not None
        and not math.isclose(
            float(gain),
            float(evo_score) - float(raw_score),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        gain = None
    if gain is None and raw_score is not None and evo_score is not None:
        gain = float(evo_score) - float(raw_score)
    benchmark_results_value = summary.get("benchmark_results", [])
    if not isinstance(benchmark_results_value, list):
        quality["invalid_benchmark_results"] += 1
        quality["warnings"].append("benchmark_results is not a list")
        benchmark_results = []
    else:
        benchmark_results = []
        for result in benchmark_results_value:
            if not isinstance(result, dict):
                quality["invalid_benchmark_results"] += 1
                quality["warnings"].append(
                    "benchmark_results contains a non-object record"
                )
                continue
            benchmark_results.append(_json_safe(result))
    status = metric("evaluation_status")
    if not isinstance(status, str):
        status = "complete" if benchmark_score is not None else "unknown"
    score_axes = (
        "coding_agent_act",
        "episode",
        "env_step",
        "token",
        "time_s",
    )
    score_history_has_explicit_axis = any(
        point.get(axis) is not None
        for point in score_history
        for axis in score_axes
    )
    return {
        "benchmark_score": benchmark_score,
        "raw_score": raw_score,
        "evo_score": evo_score,
        "gain": gain,
        "auc_coding_agent_act": auc_coding_agent_act,
        "auc": _multi_axis_auc(auc_points),
        "evaluation_status": status,
        "budget": budget,
        "score_history": score_history,
        "score_history_has_explicit_axis": score_history_has_explicit_axis,
        "ig_history": ig_history,
        "trajectory_kl_mode": trajectory_kl_mode,
        "ig_filters": ig_filters,
        "occupancy_history": occupancy_history,
        "coding_agent_history": coding_agent_history,
        "resource_history": resource_history,
        "benchmark_results": benchmark_results,
        "event_counts": dict(event_counts),
        "raw_event_count": len(events),
        "quality": quality,
    }


def load_registry(data_dir: Path) -> list:
    path = data_dir / "registry.toml"
    if not path.exists():
        return []
    try:
        runs = tomllib.loads(path.read_text()).get("runs", [])
        return runs if isinstance(runs, list) else []
    except (OSError, tomllib.TOMLDecodeError):
        return []


def discover_entries(data_dir: Path) -> list[dict]:
    """Use run files directly when aggregate.py has not produced a registry."""
    entries = []
    runs_root = data_dir / "runs"
    if not runs_root.is_dir():
        return entries
    for summary_path in sorted(runs_root.rglob("summary.json")):
        run_path = summary_path.parent
        try:
            summary = _strict_json_loads(summary_path.read_text())
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(summary, dict):
            continue
        try:
            relative = str(run_path.relative_to(data_dir))
            parts = run_path.relative_to(runs_root).parts
            game, agent = parts[-3], parts[-2]
        except (ValueError, IndexError):
            continue
        entries.append({
            "run_id": summary.get("run_id", run_path.name),
            "game": summary.get("game", game),
            "agent": summary.get("agent", agent),
            "type": summary.get("run_type", "eval"),
            "path": relative,
            "created": summary.get("created", ""),
            "git_commit": summary.get("git_commit", ""),
            "summary": summary,
        })
    return entries


def _contained_path(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str):
        raise ValueError("path must be a string")
    root = root.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("path escapes configured root") from exc
    return candidate


def load_run(data_dir: Path, entry: dict) -> RunData:
    run_path = _contained_path(Path(data_dir), entry.get("path"))
    raw_summary = {}
    summary_path = _input_file(Path(data_dir), run_path, "summary.json")
    if summary_path.exists():
        try:
            raw_summary = _strict_json_loads(summary_path.read_text())
        except (OSError, ValueError, TypeError):
            pass
    if not isinstance(raw_summary, dict):
        raw_summary = {}
    raw_metadata = {}
    metadata_path = _input_file(Path(data_dir), run_path, "run.toml")
    if metadata_path.exists():
        try:
            raw_metadata = tomllib.loads(metadata_path.read_text())
        except (OSError, tomllib.TOMLDecodeError):
            pass
    if not isinstance(raw_metadata, dict):
        raw_metadata = {}
    entry_summary = entry.get("summary")
    metrics = dict(entry_summary) if isinstance(entry_summary, dict) else {}
    for key, value in raw_summary.items():
        if key not in {"budget", "elo_history", "h2h"}:
            metrics[key] = value
    events = _load_events(run_path, Path(data_dir))
    research = derive_research(raw_summary, metrics, events)
    event_quality = _event_quality(run_path, Path(data_dir))
    derivation_quality = research.get("quality", {})
    invalid_derived = sum(
        value
        for key, value in derivation_quality.items()
        if key.startswith("invalid_") and isinstance(value, int)
    )
    event_quality["invalid_events"] += invalid_derived
    for key, value in derivation_quality.items():
        if key == "warnings":
            event_quality["warnings"].extend(value)
        elif key not in event_quality:
            event_quality[key] = value
    research["quality"] = event_quality
    run_id = _safe_identifier(entry.get("run_id"))
    game = _safe_identifier(entry.get("game"))
    agent = _safe_identifier(entry.get("agent"))
    if not run_id or not game or not agent:
        raise ValueError("run_id, game, and agent must be scalar identifiers")
    run = RunData(
        run_id=run_id,
        game=game,
        agent=agent,
        type=_safe_identifier(entry.get("type")) or "eval",
        path=entry["path"],
        created=_safe_identifier(
            entry.get("created", raw_summary.get("created", ""))
        ) or "",
        git_commit=_safe_identifier(
            entry.get("git_commit", raw_summary.get("git_commit", ""))
        ) or "",
        metrics=metrics,
        raw_summary=raw_summary,
        raw_metadata=raw_metadata,
        events=events,
    )
    run.research = research
    return run


def load_compare(data_dir: Path) -> dict:
    path = data_dir / "reports" / "compare.toml"
    if not path.exists():
        return {}
    try:
        return tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def group_by_game(runs: list[RunData]) -> dict[str, GameData]:
    games: dict[str, GameData] = {}
    for run in runs:
        game = games.setdefault(run.game, GameData(name=run.game))
        if run.agent not in game.agents:
            game.agents.append(run.agent)
        game.runs.append(run)
    return games


def _fmt_num(value, prec=2):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{prec}f}"
    return str(value)


def _fmt_pct(value):
    return "—" if value is None else f"{float(value) * 100:.1f}%"


def _status_class(status):
    return {"complete": "success", "incomplete": "warning", "failed": "danger"}.get(status, "muted")


def _path_segment(value: Any) -> str:
    text = str(value)
    safe = "".join(
        character
        if character.isalnum() or character in "-._"
        else "-"
        for character in text
    )
    safe = safe.strip(".-")
    reserved = {
        "index.html", "compare.html", "data.json", "assets", "runs",
    }
    if safe == text and safe not in {".", ".."} and safe not in reserved:
        return safe
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return f"{(safe or 'value')[:64]}--{digest}"


def _game_href(game: str) -> str:
    return f"{_path_segment(game)}/index.html"


def _agent_href(game: str, agent: str) -> str:
    return (
        f"{_path_segment(game)}/{_path_segment(agent)}/index.html"
    )


def _run_href(run: RunData) -> str:
    return (
        f"{_path_segment(run.game)}/{_path_segment(run.agent)}/runs/"
        f"{_path_segment(run.run_id)}/index.html"
    )


def _output_path(output: Path, filename: str) -> Path:
    root = output.resolve()
    candidate = (root / filename).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("generated route escapes output directory") from exc
    return candidate


def _dashboard(runs: list[RunData]) -> dict:
    latest = runs[0] if runs else None
    score_series = []
    score_payload = []
    ig_series = []
    for run in runs:
        scores = run.research["score_history"]
        if scores and run.research.get("score_history_has_explicit_axis"):
            score_series.append({
                "label": f"{run.agent} · {run.run_id[:8]}",
                "data": [{"x": p["x"], "y": p["score"]} for p in scores],
            })
            score_payload.append({
                "label": f"{run.agent} · {run.run_id[:8]}",
                "raw_score": run.raw_score,
                "points": scores,
            })
        ig = run.research["ig_history"]
        if ig:
            ig_series.append({
                "label": f"{run.agent} · {run.run_id[:8]}",
                "data": [
                    {
                        "x": point["episode"],
                        "y": point["trajectory_kl_episode"],
                    }
                    for point in ig
                ],
            })
    complete = sum(run.evaluation_status == "complete" for run in runs)
    return {
        "latest": latest,
        "latest_research": latest.research if latest else {},
        "score_series": score_series,
        "score_payload": score_payload,
        "ig_series": ig_series,
        "complete_runs": complete,
        "run_count": len(runs),
        "game_count": len({run.game for run in runs}),
        "agent_count": len({run.agent for run in runs}),
    }


def _public_run(run: RunData) -> dict:
    return {
        "run_id": run.run_id,
        "game": run.game,
        "agent": run.agent,
        "type": run.type,
        "created": run.created,
        "git_commit": run.git_commit,
        "run_href": _run_href(run),
        "metrics": run.metrics,
        "research": run.research,
        "elo_history": run.elo_history,
        "h2h": run.h2h,
    }


CHARTS_JS = r"""(function(){'use strict';
var palette=['#e6b86a','#77d4b5','#86a9f5','#d995c7','#e77b74','#84c8d8'];
var charts={};
function color(i){return palette[i%palette.length]}
function finite(value){return typeof value==='number'&&Number.isFinite(value)}
function axes(){return{grid:{color:'rgba(145,163,181,.12)'},ticks:{color:'#8b9aad',font:{size:11}}}}
function tooltip(){return{
 backgroundColor:'#15202b',titleColor:'#f4f0e7',bodyColor:'#aab7c5',
 borderColor:'rgba(145,163,181,.25)',borderWidth:1,padding:11,cornerRadius:8,
 callbacks:{afterBody:function(items){
  if(!items||!items.length)return[];
  var raw=items[0].raw||{};
  var lines=[];
  if(raw.actId)lines.push('act: '+raw.actId);
  if(raw.status)lines.push('status: '+raw.status);
  if(raw.eventIndex)lines.push('event: '+raw.eventIndex);
  return lines;
 }}
}}
function destroy(id){if(charts[id]){charts[id].destroy();delete charts[id]}}
function dataset(value,index){
 var c=value.color||color(index);
 return Object.assign({
  label:value.label,data:value.data,showLine:value.showLine!==false,
  borderColor:c,backgroundColor:value.backgroundColor||c,
  pointRadius:value.pointRadius===undefined?3:value.pointRadius,
  pointHoverRadius:5,borderWidth:2,tension:.22,fill:false,spanGaps:false
 },value,{borderColor:c,backgroundColor:value.backgroundColor||c,spanGaps:false});
}
function chartOptions(xTitle,yTitle,extra){
 var options={
  responsive:true,maintainAspectRatio:false,
  animation:{duration:window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches?0:300},
  interaction:{intersect:false,mode:'nearest'},
  plugins:{legend:{position:'bottom',labels:{color:'#aab7c5',usePointStyle:true,padding:16}},tooltip:tooltip()},
  scales:{
   x:Object.assign(axes(),{title:{display:true,text:xTitle,color:'#8b9aad'}}),
   y:Object.assign(axes(),{title:{display:true,text:yTitle,color:'#8b9aad'}})
  }
 };
 if(extra)Object.assign(options,extra);
 return options;
}
function renderScatter(id,datasets,xTitle,yTitle,extra){
 var node=document.getElementById(id);if(!node||typeof Chart==='undefined')return null;
 destroy(id);
 charts[id]=new Chart(node.getContext('2d'),{
  type:'scatter',
  data:{datasets:datasets.map(dataset)},
  options:chartOptions(xTitle,yTitle,extra)
 });
 return charts[id];
}
function text(id,value){
 var node=document.getElementById(id);
 if(node)node.textContent=value===null||value===undefined||value===''?'—':String(value);
}
window.AgentBench=window.AgentBench||{};
window.AgentBench.lineChart=function(id,labels,datasets,extra){
 var node=document.getElementById(id);if(!node||typeof Chart==='undefined')return;
 destroy(id);
 charts[id]=new Chart(node.getContext('2d'),{
  type:'line',data:{labels:labels,datasets:datasets.map(dataset)},
  options:chartOptions('observation','value',extra)
 });
};
window.AgentBench.scatterChart=function(id,datasets,extra){
 return renderScatter(id,datasets,'coding-agent act','benchmark score',extra);
};
window.AgentBench.seriesChart=function(config){
 return renderScatter(
  config.canvasId,config.datasets||[],config.xTitle||'observation',
  config.yTitle||'value',config.options||null
 );
};
window.AgentBench.multiAxisScore=function(config){
 var select=document.getElementById(config.selectId);
 var labels={
  coding_agent_act:'coding-agent act',episode:'rollout episode',
  env_step:'environment step',token:'token consumption',time_s:'wall time (s)'
 };
 function render(){
  var axis=select?select.value:'coding_agent_act';
  var series=[];
  (config.runs||[]).forEach(function(run,runIndex){
   [
    {key:'evo',fallback:'score',name:'evolved',color:color(runIndex*3+1),axis:'y'},
    {key:'raw',name:'raw',color:color(runIndex*3),axis:'y'},
    {key:'gain',name:'gain',color:color(runIndex*3+2),axis:'gain'}
   ].forEach(function(metric){
    var points=[];
    var finiteCount=0;
    (run.points||[]).forEach(function(point){
     var y=point[metric.key];
     if(!finite(y)&&metric.fallback)y=point[metric.fallback];
     if(finite(point[axis])){
      if(finite(y))finiteCount+=1;
      points.push({
       x:point[axis],y:finite(y)?y:null,eventIndex:point.event_index||0,
       actId:point.act_id||null,status:point.status||null
      });
     }
    });
    points.sort(function(a,b){return a.x-b.x||a.eventIndex-b.eventIndex});
    if(finiteCount){
     series.push({
      label:run.label+' · '+metric.name,data:points,color:metric.color,
      yAxisID:metric.axis
     });
    }
   });
  });
  var y=Object.assign(axes(),{
   min:0,max:1,title:{display:true,text:'benchmark score / pass rate',color:'#8b9aad'}
  });
  var gain=Object.assign(axes(),{
   position:'right',title:{display:true,text:'gain (evo − raw)',color:'#8b9aad'},
   grid:{drawOnChartArea:false}
  });
  renderScatter(
   config.canvasId,series,labels[axis]||axis,'benchmark score',
   {scales:{x:Object.assign(axes(),{title:{display:true,text:labels[axis]||axis,color:'#8b9aad'}}),y:y,gain:gain}}
  );
 }
 if(select)select.addEventListener('change',render);
 render();
};
window.AgentBench.distributionChart=function(id,decision){
 var actions=decision&&Array.isArray(decision.legal_action_ids)?decision.legal_action_ids:[];
 var oldValues=decision&&Array.isArray(decision.old_probabilities)?decision.old_probabilities:[];
 var newValues=decision&&Array.isArray(decision.new_probabilities)?decision.new_probabilities:[];
 var node=document.getElementById(id);if(!node||typeof Chart==='undefined')return null;
 destroy(id);
 charts[id]=new Chart(node.getContext('2d'),{
  type:'bar',
  data:{labels:actions,datasets:[
   {label:'old / reference',data:oldValues,backgroundColor:'#e6b86aaa',borderColor:'#e6b86a',borderWidth:1},
   {label:'new / active',data:newValues,backgroundColor:'#77d4b5aa',borderColor:'#77d4b5',borderWidth:1}
  ]},
  options:chartOptions('legal action ID','probability',{
   scales:{
    x:Object.assign(axes(),{title:{display:true,text:'legal action ID',color:'#8b9aad'}}),
    y:Object.assign(axes(),{min:0,max:1,title:{display:true,text:'probability',color:'#8b9aad'}})
   }
  })
 });
 return charts[id];
};
window.AgentBench.episodeExplorer=function(config){
 var episodes=config.episodes||[];
 var episodeFilter=document.getElementById(config.episodeFilterId);
 var opponentFilter=document.getElementById(config.opponentFilterId);
 var playerFilter=document.getElementById(config.playerFilterId);
 var statusFilter=document.getElementById(config.statusFilterId);
 var decisionSelect=document.getElementById(config.decisionSelectId);
 function matches(point,control,key){
  if(!control||control.value==='')return true;
  var value=point[key]===null||point[key]===undefined?'unknown':String(point[key]);
  return value===control.value;
 }
 function matchingMetadata(){
  return episodes.filter(function(point){
   return matches(point,opponentFilter,'opponent_name')&&
    matches(point,playerFilter,'player_id')&&
    matches(point,statusFilter,'status');
  });
 }
 function repopulateEpisodes(){
  if(!episodeFilter)return;
  var current=episodeFilter.value;
  var candidates=matchingMetadata();
  var values=[];
  candidates.forEach(function(point){
   var value=String(point.episode);
   if(values.indexOf(value)<0)values.push(value);
  });
  episodeFilter.textContent='';
  var allOption=document.createElement('option');
  allOption.value='';allOption.textContent='all episodes';
  episodeFilter.appendChild(allOption);
  values.forEach(function(value){
   var option=document.createElement('option');
   option.value=value;option.textContent=value;
   episodeFilter.appendChild(option);
  });
  episodeFilter.value=values.indexOf(current)>=0?current:(values[0]||'');
 }
 function selectedEpisode(){
  var filtered=matchingMetadata().filter(function(point){
   return matches(point,episodeFilter,'episode');
  });
  return filtered.length?filtered[0]:null;
 }
 function renderDecision(point){
  var decisions=point&&Array.isArray(point.decisions)?point.decisions:[];
  if(decisionSelect){
   var previous=decisionSelect.value;
   decisionSelect.textContent='';
   decisions.forEach(function(decision,index){
    var option=document.createElement('option');
    option.value=String(index);
    option.textContent='decision '+String(decision.decision_index||index+1);
    decisionSelect.appendChild(option);
   });
   if(previous&&Number(previous)<decisions.length)decisionSelect.value=previous;
   decisionSelect.disabled=!decisions.length;
  }
  var selected=decisions.length?decisions[Number(decisionSelect&&decisionSelect.value||0)]:null;
  window.AgentBench.distributionChart(config.distributionCanvasId,selected);
  text(config.selectedActionId,selected&&selected.selected_action_id);
  text(config.supportId,selected&&selected.legal_action_ids&&selected.legal_action_ids.join(', '));
  text(config.supportIdentityId,selected&&selected.support_id);
  text(config.schemaId,selected&&selected.action_schema_version);
  text(config.oldProbabilitiesId,selected&&selected.old_probabilities&&selected.old_probabilities.join(', '));
  text(config.newProbabilitiesId,selected&&selected.new_probabilities&&selected.new_probabilities.join(', '));
  text(config.contextId,selected&&(selected.context_ref||(
   selected.context?JSON.stringify(selected.context,null,2):null
  )));
  text(config.errorId,selected&&selected.errors&&selected.errors.join('; '));
 }
 function render(){
  var point=selectedEpisode();
  var decisions=point&&Array.isArray(point.decisions)?point.decisions:[];
  renderScatter(
   config.klCanvasId,
   decisions.length?[{label:'local policy KL',data:decisions.map(function(decision,index){
    return{x:decision.decision_index||index+1,y:decision.local_policy_kl};
   }),color:'#77d4b5'}]:[],
   'decision index','nats / decision',
   {scales:{
    x:Object.assign(axes(),{title:{display:true,text:'decision index',color:'#8b9aad'}}),
    y:Object.assign(axes(),{beginAtZero:true,title:{display:true,text:'nats / decision',color:'#8b9aad'}})
   }}
  );
  text(config.episodeSummaryId,point?
   'episode '+point.episode+' · '+point.status+' · '+(
    point.trajectory_kl_episode===null?'missing':point.trajectory_kl_episode+' nats / episode'
   ):'No matching episode');
  renderDecision(point);
 }
 if(episodeFilter)episodeFilter.addEventListener('change',render);
 [opponentFilter,playerFilter,statusFilter].forEach(function(control){
  if(control)control.addEventListener('change',function(){
   repopulateEpisodes();render();
  });
 });
 if(decisionSelect)decisionSelect.addEventListener('change',function(){
  renderDecision(selectedEpisode());
 });
 repopulateEpisodes();render();
};
})();"""


def build_site(data_dir, output, template_dir=None):
    if jinja2 is None:
        raise ImportError("jinja2 required: pip install jinja2")
    data_dir = Path(data_dir)
    output = Path(output)
    template_dir = Path(template_dir) if template_dir else Path(__file__).resolve().parent / "templates"
    registry = load_registry(data_dir) or discover_entries(data_dir)
    loaded_runs = []
    for entry in registry:
        if not isinstance(entry, dict):
            continue
        try:
            loaded_runs.append(load_run(data_dir, entry))
        except (KeyError, TypeError, ValueError):
            continue
    runs = sorted(
        loaded_runs,
        key=lambda run: run.created,
        reverse=True,
    )
    games = group_by_game(runs)
    compare = load_compare(data_dir)
    dashboard = _dashboard(runs)

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(template_dir)),
        autoescape=jinja2.select_autoescape(["html", "xml"]),
    )
    def tojson(value):
        # Mark the JSON safe after escaping characters that can terminate a
        # script element.  A plain string would be HTML-escaped by Jinja and
        # produce ``&#34;`` inside executable chart configuration.
        encoded = json.dumps(
            _json_safe(value),
            ensure_ascii=False,
            allow_nan=False,
        )
        encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
        return Markup(encoded)

    env.globals.update(
        fmt_num=_fmt_num,
        fmt_pct=_fmt_pct,
        status_class=_status_class,
        game_href=_game_href,
        agent_href=_agent_href,
        run_href=_run_href,
        tojson=tojson,
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "assets").mkdir(exist_ok=True)
    (output / "assets" / "charts.js").write_text(CHARTS_JS)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    generated_routes = set()

    def render(template_name, filename, depth=0, **extra):
        template = env.get_template(template_name)
        context = {
            "title": "AgentBench Research CI",
            "page": template_name.replace(".html", ""),
            "depth": depth,
            "gen_time": generated,
            "runs": runs,
            "games": games,
            "compare": compare,
            "dashboard": dashboard,
            **extra,
        }
        path = _output_path(output, filename)
        route_key = str(path)
        if route_key in generated_routes:
            raise ValueError(f"duplicate generated route: {filename}")
        generated_routes.add(route_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(template.render(**context))

    render("index.html", "index.html")
    for game_name, game in sorted(games.items()):
        render(
            "game.html",
            _game_href(game_name),
            depth=1,
            game=game,
            game_runs=game.runs,
        )
        for agent in sorted(game.agents):
            agent_runs = sorted([run for run in game.runs if run.agent == agent], key=lambda run: run.created)
            render(
                "agent.html",
                _agent_href(game_name, agent),
                depth=2,
                game=game,
                agent=agent,
                agent_runs=agent_runs,
                agent_score_payload=[
                    {
                        "label": run.run_id[:8],
                        "raw_score": run.raw_score,
                        "points": run.research.get("score_history", []),
                    }
                    for run in agent_runs
                    if run.research.get("score_history")
                ],
            )
            for run in agent_runs:
                render(
                    "run.html",
                    _run_href(run),
                    depth=4,
                    game=game,
                    agent=agent,
                    run=run,
                    run_payload=_public_run(run),
                )
    render("compare.html", "compare.html")

    public_payload = {
        "runs": [_public_run(run) for run in runs],
        "games": {name: {"agents": game.agents, "run_count": len(game.runs)} for name, game in games.items()},
        "dashboard": {
            "complete_runs": dashboard["complete_runs"],
            "run_count": dashboard["run_count"],
            "score_series": dashboard["score_series"],
            "score_payload": dashboard["score_payload"],
            "ig_series": dashboard["ig_series"],
        },
        "compare": compare,
    }
    (output / "data.json").write_text(json.dumps(
        _json_safe(public_payload),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ))
    print(f"Built: {len(runs)} runs, {len(games)} games -> {output}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Build static research CI report")
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--output", default="./_site")
    parser.add_argument("--templates", default=None)
    args = parser.parse_args()
    build_site(args.data_dir, args.output, args.templates)


if __name__ == "__main__":
    main()
