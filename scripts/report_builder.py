#!/usr/bin/env python3
"""Build a static research report from AgentBench run data.

The builder keeps ``summary.json`` as a convenient derived snapshot while
reading ``events.jsonl`` when available.  Unknown event types and malformed
individual lines are ignored so older and newer providers can share the CI
page without changing the raw data contract.
"""

import argparse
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


def _load_events(run_path: Path) -> list[dict]:
    event_path = run_path / "events.jsonl"
    if not event_path.exists():
        return []
    events = []
    try:
        lines = event_path.read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            record = json.loads(line)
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


def _stable_unique(values: list[Any]) -> list[Any]:
    result = []
    seen = set()
    for value in values:
        marker = (type(value).__name__, str(value))
        if value is not None and marker not in seen:
            seen.add(marker)
            result.append(value)
    return result


def _event_quality(run_path: Path) -> dict:
    """Count malformed/unknown records without hiding the usable records."""
    path = run_path / "events.jsonl"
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
            event = json.loads(line)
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
        event_type = event.get("event_type", event.get("event"))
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
            score = _strict_finite_number(
                _first(item, "score", "benchmark_score", "evo_score", "y")
            )
            raw = _strict_finite_number(
                _first(item, "raw", "raw_score", "performance_raw")
            )
            evo = _strict_finite_number(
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
            point = {
                "event_index": index,
                "x": x if x is not None else index,
                "act_id": item.get("act_id"),
                "coding_agent_act": _strict_optional_nonnegative(
                    _first(item, "coding_agent_act", "act", "step", "x")
                ),
                "episode": _strict_optional_nonnegative(item.get("episode")),
                "env_step": _strict_optional_nonnegative(item.get("env_step")),
                "token": _strict_optional_nonnegative(item.get("token")),
                "time_s": _strict_optional_nonnegative(item.get("time_s")),
                "score": score,
                "raw": raw,
                "evo": evo,
                "gain": gain,
                "status": item.get(
                    "evaluation_status",
                    "complete" if score is not None else "unknown",
                ),
            }
        elif isinstance(item, (int, float)):
            score = _strict_finite_number(item)
            point = {
                "event_index": index,
                "x": index,
                "act_id": None,
                "coding_agent_act": index,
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
        else:
            continue
        if score is not None:
            normalised.append(point)
    return normalised


def _score_point(event: dict, event_index: int, fallback_act: int) -> dict:
    raw = _strict_finite_number(
        _first(event, "raw_score", "performance_raw", "raw")
    )
    evo = _strict_finite_number(
        _first(
            event,
            "evo_score",
            "benchmark_score",
            "score",
            "evaluation_win_rate",
            "evo",
        )
    )
    gain = _strict_finite_number(
        _first(event, "gain", "performance_gain")
    )
    if gain is None and raw is not None and evo is not None:
        gain = float(evo) - float(raw)
    coding_agent_act = _strict_optional_nonnegative(
        event.get("coding_agent_act", fallback_act)
    )
    return {
        "event_index": event_index,
        "x": coding_agent_act,
        "act_id": event.get("act_id"),
        "coding_agent_act": coding_agent_act,
        "episode": _strict_optional_nonnegative(event.get("episode")),
        "env_step": _strict_optional_nonnegative(event.get("env_step")),
        "token": _strict_optional_nonnegative(event.get("token")),
        "time_s": _strict_optional_nonnegative(event.get("time_s")),
        "score": evo,
        "raw": raw,
        "evo": evo,
        "gain": gain,
        "status": event.get(
            "evaluation_status",
            "complete" if evo is not None else "unknown",
        ),
    }


def _normalise_kl_decision(
    decision: Any,
    expected_kl: float,
    index: int,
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
        if (
            not isinstance(actions, list)
            or not actions
            or len({str(action) for action in actions}) != len(actions)
            or not isinstance(old, list)
            or not isinstance(new, list)
            or len(old) != len(actions)
            or len(new) != len(actions)
        ):
            return None
        old_values = [_strict_nonnegative_number(value) for value in old]
        new_values = [_strict_nonnegative_number(value) for value in new]
        if any(value is None for value in old_values + new_values):
            return None
    else:
        actions = []
        old_values = None
        new_values = None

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
        "selected_action_id": decision.get("selected_action_id"),
        "legal_action_ids": actions,
        "old_probabilities": old_values,
        "new_probabilities": new_values,
        "context_ref": decision.get("context_ref"),
        "context": decision.get("context"),
        "action_schema_version": decision.get("action_schema_version"),
        "support_id": decision.get("support_id"),
        "errors": error_value,
    }


def _trapezoid_auc(points: list[dict]) -> float | None:
    """Integrate complete score points, breaking at explicit missing values."""
    total = 0.0
    previous = None
    complete_points = 0
    for point in points:
        score = point.get("score")
        x = point.get("x")
        if score is None or x is None:
            previous = None
            continue
        current = (float(x), float(score))
        complete_points += 1
        if previous is not None:
            dx = current[0] - previous[0]
            if dx < 0:
                raise ValueError("score history x values must be non-decreasing")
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
        for point in points:
            x = point.get(axis)
            score = point.get("score")
            if x is None or score is None:
                previous = None
                continue
            current = (float(x), float(score))
            complete += 1
            if previous is not None:
                dx = current[0] - previous[0]
                if dx < 0:
                    raise ValueError(f"{axis} AUC x values must be non-decreasing")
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

    act_order = {}
    act_count = 0
    for event in events:
        if event.get("event_type", event.get("event")) != "coding_agent_act":
            continue
        act_id = event.get("act_id")
        if act_id is not None and act_id not in act_order:
            act_count += 1
            act_order[act_id] = act_count

    score_history = []
    auc_points = []
    fallback_x = 0
    for event_index, event in enumerate(events, start=1):
        event_type = event.get("event_type", event.get("event"))
        if event_type not in {"act_evaluation", "benchmark_evaluation", "evaluation"}:
            continue
        fallback_x += 1
        act_id = event.get("act_id")
        point = _score_point(
            event,
            event_index,
            act_order.get(act_id, fallback_x),
        )
        if point["score"] is None:
            if point["status"] in {"incomplete", "failed"}:
                score_history.append(point)
                auc_points.append(point)
            continue
        score_history.append(point)
        auc_points.append(point)
    if not score_history:
        score_history = _normalise_score_history(
            summary.get("score_history") or summary.get("benchmark_history")
        )
        auc_points = list(score_history)
    if not score_history and metric("benchmark_score", "evo_score") is not None:
        summary_raw = _strict_finite_number(metric("raw_score", "performance_raw"))
        summary_evo = _strict_finite_number(metric("benchmark_score", "evo_score"))
        summary_gain = _strict_finite_number(metric("gain", "performance_gain"))
        if (
            summary_gain is None
            and summary_raw is not None
            and summary_evo is not None
        ):
            summary_gain = float(summary_evo) - float(summary_raw)
        summary_point = {
            "event_index": 1,
            "x": _strict_optional_nonnegative(
                budget.get("learning_coding_agent_acts", 0)
            ),
            "act_id": None,
            "coding_agent_act": _strict_optional_nonnegative(
                budget.get("learning_coding_agent_acts", 0)
            ),
            "episode": _strict_optional_nonnegative(
                budget.get("learning_episodes")
            ),
            "env_step": _strict_optional_nonnegative(
                budget.get("learning_env_steps")
            ),
            "token": _strict_optional_nonnegative(
                budget.get("learning_total_tokens")
            ),
            "time_s": _strict_optional_nonnegative(
                budget.get("learning_time_s")
            ),
            "score": summary_evo,
            "raw": summary_raw,
            "evo": summary_evo,
            "gain": summary_gain,
            "status": metric("evaluation_status") or "complete",
        }
        score_history = [summary_point]
        auc_points = [summary_point]
    auc_coding_agent_act = metric("auc_coding_agent_act")
    if auc_coding_agent_act is None:
        auc_coding_agent_act = _trapezoid_auc(score_history)

    ig_history = []
    for index, event in enumerate(events, start=1):
        if event.get("event_type", event.get("event")) != "policy_kl_trace":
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
                    )
                    if normalised is None:
                        aligned = False
                        break
                    normalised_decisions.append(normalised)
        declared_status = event.get("measurement_status")
        status_allows_complete = (
            declared_status == "complete"
            if decisions_present
            else declared_status in {None, "complete"}
        )
        complete = (
            valid_trace
            and aligned
            and status_allows_complete
        )
        trajectory_kl_episode = sum(values) if complete else None
        if (
            trajectory_kl_episode is not None
            and not math.isfinite(trajectory_kl_episode)
        ):
            complete = False
            trajectory_kl_episode = None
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
        ig_history.append({
            "episode": event.get("episode", index),
            "trajectory_kl_episode": trajectory_kl_episode,
            "mean_local_policy_kl": mean_local_policy_kl,
            "ig": trajectory_kl_episode,
            "decision_steps": steps,
            "status": display_status,
            "estimand": event.get("estimand", "legacy_unspecified"),
            "direction": event.get("direction"),
            "log_base": event.get("log_base"),
            "rollout_source": event.get("rollout_source"),
            "epsilon": _strict_finite_number(event.get("epsilon")),
            "version_before": event.get("version_before"),
            "version_after": event.get("version_after"),
            "opponent_name": _first(
                event,
                "opponent_name",
                "opponent",
            ) or _first(metadata, "opponent_name", "opponent"),
            "seed": (
                event.get("seed")
                if event.get("seed") is not None
                else metadata.get("seed")
            ),
            "player_id": _first(
                event,
                "player_id",
                "agent_player_id",
            ) if _first(event, "player_id", "agent_player_id") is not None
            else _first(metadata, "player_id", "agent_player_id"),
            "errors": (
                event.get("errors")
                if isinstance(event.get("errors"), list)
                else []
            ),
            "metadata": metadata,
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

    occupancy_history = []
    for index, event in enumerate(events, start=1):
        if event.get("event_type", event.get("event")) != "occupancy":
            continue
        shift = _first(event, "occupancy_shift", "shift", "kl")
        state_ids = event.get("state_ids")
        occupancy_history.append({
            "episode": event.get("episode", index),
            "shift": _strict_optional_nonnegative(shift),
            "state_count": event.get("state_count", len(state_ids) if isinstance(state_ids, list) else None),
            "reference_state_count": event.get("reference_state_count"),
        })

    coding_agent_history = []
    observed_act = 0
    for event_index, event in enumerate(events, start=1):
        if event.get("event_type", event.get("event")) != "coding_agent_act":
            continue
        observed_act += 1
        coding_agent_history.append({
            "event_index": event_index,
            "coding_agent_act": _strict_optional_nonnegative(
                event.get("coding_agent_act", observed_act)
            ),
            "act_id": event.get("act_id"),
            "provider": event.get("provider"),
            "status": event.get("status"),
            "version_before": event.get("version_before"),
            "version_after": event.get("version_after"),
            "changed_files": (
                event.get("changed_files")
                if isinstance(event.get("changed_files"), list)
                else []
            ),
            "tool_call_count": _strict_optional_nonnegative(
                event.get("tool_call_count")
            ),
            "prompt_tokens": _strict_optional_nonnegative(
                event.get("prompt_tokens")
            ),
            "completion_tokens": _strict_optional_nonnegative(
                event.get("completion_tokens")
            ),
            "total_tokens": _strict_optional_nonnegative(
                event.get("total_tokens")
            ),
            "token_accuracy": event.get("token_accuracy"),
            "elapsed_time_s": _strict_optional_nonnegative(
                event.get("elapsed_time_s")
            ),
            "started_at": event.get("started_at"),
            "finished_at": event.get("finished_at"),
            "raw_output_ref": event.get("raw_output_ref"),
            "error": event.get("error"),
        })

    resource_events = [
        (event_index, event)
        for event_index, event in enumerate(events, start=1)
        if event.get("event_type", event.get("event")) == "resource"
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
        resource_history.append({
            "event_index": event_index,
            "timestamp": timestamp,
            "time_s": time_s,
            "cpu_percent": _strict_optional_nonnegative(
                _first(event, "cpu_percent", "cpu_pct")
            ),
            "rss_mb": _strict_optional_nonnegative(event.get("rss_mb")),
            "vms_mb": _strict_optional_nonnegative(event.get("vms_mb")),
            "gpu_util": _strict_optional_nonnegative(event.get("gpu_util")),
            "gpu_mem_mb": _strict_optional_nonnegative(
                event.get("gpu_mem_mb")
            ),
        })

    event_counts = Counter(event.get("event_type", event.get("event", "unknown")) for event in events)
    benchmark_score = metric("benchmark_score", "evo_score")
    raw_score = metric("raw_score", "performance_raw")
    evo_score = metric("evo_score", "performance_evo", "benchmark_score")
    gain = metric("gain", "performance_gain")
    if gain is None and raw_score is not None and evo_score is not None:
        gain = float(evo_score) - float(raw_score)
    status = metric("evaluation_status")
    if status is None:
        status = "complete" if benchmark_score is not None else "unknown"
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
        "ig_history": ig_history,
        "ig_filters": ig_filters,
        "occupancy_history": occupancy_history,
        "coding_agent_history": coding_agent_history,
        "resource_history": resource_history,
        "benchmark_results": summary.get("benchmark_results", []),
        "event_counts": dict(event_counts),
        "raw_event_count": len(events),
        "quality": summary.get("event_quality", {}),
    }


def load_registry(data_dir: Path) -> list:
    path = data_dir / "registry.toml"
    if not path.exists():
        return []
    try:
        return tomllib.loads(path.read_text()).get("runs", [])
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
            summary = json.loads(summary_path.read_text())
        except (OSError, json.JSONDecodeError):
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


def load_run(data_dir: Path, entry: dict) -> RunData:
    run_path = data_dir / entry["path"]
    raw_summary = {}
    summary_path = run_path / "summary.json"
    if summary_path.exists():
        try:
            raw_summary = json.loads(summary_path.read_text())
        except (OSError, json.JSONDecodeError):
            pass
    raw_metadata = {}
    metadata_path = run_path / "run.toml"
    if metadata_path.exists():
        try:
            raw_metadata = tomllib.loads(metadata_path.read_text())
        except (OSError, tomllib.TOMLDecodeError):
            pass
    metrics = dict(entry.get("summary", {}))
    for key, value in raw_summary.items():
        if key not in {"budget", "elo_history", "h2h"}:
            metrics[key] = value
    research = derive_research(raw_summary, metrics, _load_events(run_path))
    research["quality"] = _event_quality(run_path)
    run = RunData(
        run_id=entry["run_id"],
        game=entry["game"],
        agent=entry["agent"],
        type=entry.get("type", "eval"),
        path=entry["path"],
        created=entry.get("created", raw_summary.get("created", "")),
        git_commit=entry.get("git_commit", raw_summary.get("git_commit", "")),
        metrics=metrics,
        raw_summary=raw_summary,
        raw_metadata=raw_metadata,
        events=_load_events(run_path),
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
    return safe or "unknown"


def _run_href(run: RunData) -> str:
    return "/".join(
        _path_segment(value)
        for value in (run.game, run.agent, "runs", run.run_id)
    ) + "/index.html"


def _dashboard(runs: list[RunData]) -> dict:
    latest = runs[0] if runs else None
    score_series = []
    score_payload = []
    ig_series = []
    for run in runs:
        scores = run.research["score_history"]
        if scores:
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
function tooltip(){return{backgroundColor:'#15202b',titleColor:'#f4f0e7',bodyColor:'#aab7c5',borderColor:'rgba(145,163,181,.25)',borderWidth:1,padding:11,cornerRadius:8}}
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
    (run.points||[]).forEach(function(point){
     var y=point[metric.key];
     if(!finite(y)&&metric.fallback)y=point[metric.fallback];
     if(finite(point[axis])&&finite(y)){
      points.push({x:point[axis],y:y,eventIndex:point.event_index||0});
     }
    });
    points.sort(function(a,b){return a.x-b.x||a.eventIndex-b.eventIndex});
    if(points.length){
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
 function selectedEpisode(){
  var filtered=episodes.filter(function(point){
   return matches(point,episodeFilter,'episode')&&
    matches(point,opponentFilter,'opponent_name')&&
    matches(point,playerFilter,'player_id')&&
    matches(point,statusFilter,'status');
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
 [episodeFilter,opponentFilter,playerFilter,statusFilter].forEach(function(control){
  if(control)control.addEventListener('change',render);
 });
 if(decisionSelect)decisionSelect.addEventListener('change',function(){
  renderDecision(selectedEpisode());
 });
 render();
};
})();"""


def build_site(data_dir, output, template_dir=None):
    if jinja2 is None:
        raise ImportError("jinja2 required: pip install jinja2")
    data_dir = Path(data_dir)
    output = Path(output)
    template_dir = Path(template_dir) if template_dir else Path(__file__).resolve().parent / "templates"
    registry = load_registry(data_dir) or discover_entries(data_dir)
    runs = sorted([load_run(data_dir, entry) for entry in registry], key=lambda run: run.created, reverse=True)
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
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
        return Markup(encoded)

    env.globals.update(
        fmt_num=_fmt_num,
        fmt_pct=_fmt_pct,
        status_class=_status_class,
        run_href=_run_href,
        tojson=tojson,
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "assets").mkdir(exist_ok=True)
    (output / "assets" / "charts.js").write_text(CHARTS_JS)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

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
        path = output / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(template.render(**context))

    render("index.html", "index.html")
    for game_name, game in sorted(games.items()):
        render("game.html", f"{game_name}/index.html", depth=1, game=game, game_runs=game.runs)
        for agent in sorted(game.agents):
            agent_runs = sorted([run for run in game.runs if run.agent == agent], key=lambda run: run.created)
            render("agent.html", f"{game_name}/{agent}/index.html", depth=2, game=game, agent=agent, agent_runs=agent_runs)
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

    (output / "data.json").write_text(json.dumps({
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
    }, indent=2, ensure_ascii=False, allow_nan=False))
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
