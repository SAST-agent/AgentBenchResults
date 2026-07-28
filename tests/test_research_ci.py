import importlib.util
import hashlib
import inspect
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ["rank01", "rank03", "rank04", "rank06", "rank07", "rank08", "rank11", "rank12", "rank14", "rank15"]
VALIDATION = ["rank05", "rank09", "rank13"]
TEST = ["rank02", "rank10", "rank16"]
LOCAL_KL = sum(
    p * math.log(p / q)
    for p, q in zip((0.7475, 0.2525), (0.5, 0.5))
)
PROTOCOL_VERSION = "24-miracle-research-v1"
BENCHMARK_VERSION = "24m-frozen-v1"
MANIFEST_SCHEMA_VERSION = "24-miracle-research-manifest-v1"
SEED_MAX = 0x7FFF_FFFF


def _case_identities():
    return [
        {
            "case_id": f"24m-test-{opponent}-c{camp}-m{map_type}-d{day}-r{repeat:02d}",
            "opponent": opponent,
            "evaluated_agent_camp": camp,
            "map_type": map_type,
            "day_time": day,
            "repeat": repeat,
        }
        for opponent in TEST
        for camp in (0, 1)
        for map_type in (0, 1)
        for day in (0, 1)
        for repeat in (1, 2, 3)
    ]


def _fake_seed_bundle(index):
    return {
        "logic_seed": 1000 + index,
        "evaluated_agent_seed": 2000 + index,
        "opponent_seed": 3000 + index,
    }


def _benchmark_results():
    return [dict(identity, seeds=_fake_seed_bundle(index), result="win", status="complete")
            for index, identity in enumerate(_case_identities(), start=1)]


def _qualified_manifest():
    return {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "status": "AUTHORITATIVE_READY",
        "fixture_purpose": "fake_only_future_qualified_ci_test",
        "optimization_class": {
            "name": "heuristic_learning",
            "criterion": "no_backpropagation_or_gradient_updates",
        },
        "trajectory_kl": {
            "required": True,
            "epsilon": 0.01,
            "direction": "new||old",
            "rollout_source": "new_policy",
            "decision_change_rate": "not_collected",
            "failure_policy": "mark_measurement_incomplete",
        },
        "population": {"train": TRAIN, "validation": VALIDATION, "test": TEST},
        "seed_contract": {
            "type": "integer",
            "minimum": 0,
            "maximum": SEED_MAX,
            "bool_allowed": False,
        },
        "frozen_test": {
            "case_definition": [
                "opponent_version",
                "evaluated_agent_camp",
                "map_type",
                "day_time",
                "repeat",
            ],
            "case_count": 72,
            "repeats": 3,
            "requires_controllable_randomness": True,
            "authoritative_ready": True,
            "determinism_audit": {
                opponent: {"qualified": True, "reason": "fake-only future fixture"}
                for opponent in TEST
            },
            "blockers": [],
            "cases": [
                dict(identity, seeds=_fake_seed_bundle(index))
                for index, identity in enumerate(_case_identities(), start=1)
            ],
        },
    }


def _canonical_manifest_bytes(manifest):
    return (
        json.dumps(
            manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        + "\n"
    ).encode("utf-8")


def _manifest_sha(manifest):
    return hashlib.sha256(_canonical_manifest_bytes(manifest)).hexdigest()


def _decision(step=1, *, include_old=True):
    decision = {
        "decision_step": step,
        "context_ref": f"state-{step}",
        "action_schema_version": "24-miracle-command-v1",
        "support_id": f"support-{step}",
        "legal_action_ids": ["a", "b"],
        "selected_action_id": "a",
        "new_distribution": {"a": 0.75, "b": 0.25},
        "local_policy_kl": LOCAL_KL,
        "errors": [],
    }
    if include_old:
        decision["old_distribution"] = {"a": 0.5, "b": 0.5}
    return decision


def _complete_summary():
    manifest = _qualified_manifest()
    return {
        "evaluation_status": "complete",
        "protocol_version": PROTOCOL_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "research_manifest_sha256": _manifest_sha(manifest),
        "population": {"train": TRAIN, "validation": VALIDATION, "test": TEST},
        "benchmark_results": _benchmark_results(),
    }


def _complete_kl_event(*, decisions=None):
    decisions = decisions or [_decision(1)]
    return {
        "event_type": "policy_kl_trace",
        "episode": 1,
        "version_before": "v0",
        "version_after": "v1",
        "measurement_status": "complete",
        "epsilon": 0.01,
        "direction": "new||old",
        "log_base": "e",
        "rollout_source": "new_policy",
        "estimand": "epsilon_regularized_local_kl_sum_under_new_policy_occupancy",
        "decision_steps": len(decisions),
        "errors": [],
        "decisions": decisions,
    }


def _load_report_builder():
    spec = importlib.util.spec_from_file_location(
        "report_builder", ROOT / "scripts" / "report_builder.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _derive_miracle(summary, events):
    manifest = _qualified_manifest()
    report_builder = _load_report_builder()
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            report_builder,
            "APPROVED_MIRACLE_MANIFESTS",
            _test_only_approval(manifest),
        )
        return report_builder._derive_research(
            "24_miracle",
            summary,
            events,
            manifest,
            _manifest_sha(manifest),
        )


def _write_fixture(root: Path, *, evaluation_status="incomplete"):
    run = root / "runs" / "24_miracle" / "miracle_hl" / "research-001"
    run.mkdir(parents=True)
    (run / "run.toml").write_text(
        '[run]\nrun_id="research-001"\ngame="24_miracle"\nagent="miracle_hl"\ntype="rule_iter"\n',
        encoding="utf-8",
    )
    manifest = _qualified_manifest()
    summary = {
        "run_id": "research-001",
        "game": "24_miracle",
        "agent": "miracle_hl",
        "run_type": "rule_iter",
        "raw_score": 0.25,
        "evo_score": 0.5,
        "benchmark_score": 0.5,
        "gain": 0.25,
        "evaluation_status": evaluation_status,
        "protocol_version": PROTOCOL_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "research_manifest_sha256": _manifest_sha(manifest),
        "budget": {
            "learning_coding_agent_acts": 2,
            "learning_total_tokens": None,
            "evaluation_episodes": 72,
        },
        "population": {"train": TRAIN, "validation": VALIDATION, "test": TEST},
        "benchmark_results": _benchmark_results(),
    }
    (run / "research_manifest.json").write_bytes(
        _canonical_manifest_bytes(manifest)
    )
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    complete_event = _complete_kl_event(decisions=[_decision(1), _decision(2)])
    complete_event.update({
        "trace": [LOCAL_KL, LOCAL_KL],
        "trajectory_kl_episode": 2 * LOCAL_KL,
        "mean_local_policy_kl": LOCAL_KL,
    })
    events = [
        complete_event,
        {
            "event_type": "policy_kl_trace", "episode": 2,
            "measurement_status": "incomplete", "trace": [0.4, None],
            "decision_steps": 2, "epsilon": 0.01, "direction": "new||old",
            "rollout_source": "new_policy",
            "decisions": [_decision(1), _decision(2, include_old=False)],
        },
        {"event_type": "act_evaluation", "coding_agent_act": 0, "score": 0.25},
        {"event_type": "act_evaluation", "coding_agent_act": 2, "score": 0.5},
    ]
    (run / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    return run


def test_aggregate_retains_research_summary_fields(tmp_path):
    _write_fixture(tmp_path, evaluation_status="complete")
    registry = tmp_path / "registry.toml"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "aggregate.py"),
         "--data-dir", str(tmp_path), "--output", str(registry)],
        check=True,
    )
    parsed = tomllib.loads(registry.read_text(encoding="utf-8"))
    summary = parsed["runs"][0]["summary"]
    assert summary["benchmark_score"] == 0.5
    assert summary["raw_score"] == 0.25
    assert summary["evo_score"] == 0.5
    assert summary["gain"] == 0.25
    assert summary["evaluation_status"] == "complete"
    assert summary["protocol_version"] == PROTOCOL_VERSION
    assert summary["benchmark_version"] == BENCHMARK_VERSION
    assert summary["research_manifest_sha256"] == _manifest_sha(
        _qualified_manifest()
    )


def test_ci_report_visualizes_kl_gaps_budget_auc_population_and_cases(tmp_path):
    _write_fixture(tmp_path)
    registry = tmp_path / "registry.toml"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "aggregate.py"),
         "--data-dir", str(tmp_path), "--output", str(registry)],
        check=True,
    )
    output = tmp_path / "_site"
    report_builder = _load_report_builder()
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            report_builder,
            "APPROVED_MIRACLE_MANIFESTS",
            _test_only_approval(),
        )
        report_builder.build_site(tmp_path, output)
    html = (output / "24_miracle" / "miracle_hl" / "index.html").read_text(
        encoding="utf-8"
    )
    data = json.loads((output / "data.json").read_text(encoding="utf-8"))
    assert "Research evaluation" in html
    assert "Benchmark score" in html
    assert "Trajectory KL" in html
    assert "incomplete measurements remain gaps" in html
    assert "Budget ledger" in html
    assert "Budget AUC" in html
    assert "Population split" in html
    assert "Frozen benchmark cases" in html
    assert "24m-test-rank02-c0-m0-d0-r01" in html
    research = data["runs"][0]["research"]
    assert research["evaluation_status"] == "incomplete"
    assert research["kl_history"][0]["trajectory_kl_episode"] == pytest.approx(2 * LOCAL_KL)
    assert research["kl_history"][1]["trajectory_kl_episode"] is None
    assert research["auc"]["auc_coding_agent_act"] == 0.75
    assert research["case_coverage"] == {"complete": 72, "failed": 0, "incomplete": 0, "total": 72}
    assert research["protocol_version"] == PROTOCOL_VERSION
    assert research["research_manifest_sha256"] == _manifest_sha(
        _qualified_manifest()
    )
    assert research["manifest_declared_ready"] is True
    assert research["manifest_approved"] is True
    assert research["authoritative_ready"] is False
    assert research["randomness_status"] == "incomplete"
    assert research["manifest_approval_status"] == "approved"
    assert "Protocol version" in html
    assert "Manifest SHA-256" in html
    assert "Authoritative readiness" in html
    assert "decision_change_rate" not in json.dumps(data)


@pytest.mark.parametrize("mutation", [
    lambda event: event.pop("epsilon"),
    lambda event: event.update(epsilon=0.1),
    lambda event: event.update(direction="old||new"),
    lambda event: event.update(rollout_source="old_policy"),
    lambda event: event["decisions"][0]["new_distribution"].update(a=-0.1, b=1.1),
    lambda event: event["decisions"][0]["new_distribution"].update(a=float("nan"), b=0.25),
    lambda event: event["decisions"][0]["new_distribution"].update(a=float("inf"), b=0.25),
    lambda event: event["decisions"][0]["new_distribution"].update(a=True, b=0),
    lambda event: event["decisions"][0].update(new_distribution={"a": 1.0}),
    lambda event: event["decisions"][0].update(new_distribution={"a": 0.7, "b": 0.2}),
    lambda event: event["decisions"][0].update(old_distribution={"a": 0.5, "b": 0.4, "c": 0.1}),
])
def test_complete_kl_rejects_invalid_raw_schema(tmp_path, mutation):
    _write_fixture(tmp_path, evaluation_status="complete")
    run = tmp_path / "runs" / "24_miracle" / "miracle_hl" / "research-001"
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    events = [json.loads((run / "events.jsonl").read_text(encoding="utf-8").splitlines()[0])]
    mutation(events[0])
    with pytest.raises(ValueError):
        _derive_miracle(summary, events)


@pytest.mark.parametrize(
    "events_factory",
    [
        lambda: [],
        lambda: [{
            "event_type": "policy_kl_trace",
            "measurement_status": "incomplete",
            "decision_steps": 1,
        }],
        lambda: [{
            "event_type": "policy_kl_trace",
            "measurement_status": "failed",
            "decision_steps": 1,
        }],
        lambda: [
            _complete_kl_event(),
            {
                "event_type": "policy_kl_trace",
                "measurement_status": "incomplete",
                "decision_steps": 1,
            },
        ],
        lambda: [dict(
            _complete_kl_event(),
            version_before=None,
        )],
    ],
    ids=["empty", "only-incomplete", "only-failed", "mixed", "malformed-complete"],
)
def test_complete_summary_requires_nonempty_all_complete_strict_kl(events_factory):
    with pytest.raises(ValueError):
        _derive_miracle(_complete_summary(), events_factory())


@pytest.mark.parametrize(
    "mutation",
    [
        lambda event: event.update(version_before=""),
        lambda event: event.update(version_after=None),
        lambda event: event.update(log_base="10"),
        lambda event: event.update(errors=["query failed"]),
        lambda event: event["decisions"][0].update(decision_step=0),
        lambda event: event.update(decisions=[_decision(2), _decision(1)], decision_steps=2),
        lambda event: event.update(decisions=[_decision(1), _decision(1)], decision_steps=2),
    ],
)
def test_complete_kl_rejects_invalid_provenance_and_decision_sequence(mutation):
    event = _complete_kl_event()
    mutation(event)
    with pytest.raises(ValueError):
        _derive_miracle(_complete_summary(), [event])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("trace", [999.0]),
        ("trajectory_kl_episode", 999.0),
        ("mean_local_policy_kl", 999.0),
    ],
)
def test_complete_kl_rejects_uploaded_derived_values_that_disagree(field, value):
    event = _complete_kl_event()
    event[field] = value
    with pytest.raises(ValueError):
        _derive_miracle(_complete_summary(), [event])


@pytest.mark.parametrize("invalid_name", ["run.toml", "summary.json"])
def test_aggregate_rejects_invalid_run_metadata_instead_of_swallowing(tmp_path, invalid_name):
    run = tmp_path / "runs" / "24_miracle" / "agent" / "broken"
    run.mkdir(parents=True)
    (run / "run.toml").write_text(
        "not = [valid toml",
        encoding="utf-8",
    )
    if invalid_name == "summary.json":
        (run / "run.toml").write_text(
            '[run]\nrun_id="broken"\ngame="24_miracle"\nagent="agent"\n',
            encoding="utf-8",
        )
        (run / "summary.json").write_text("{not valid json", encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "aggregate.py"),
            "--data-dir",
            str(tmp_path),
            "--output",
            str(tmp_path / "registry.toml"),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0


@pytest.mark.parametrize("kind", ["duplicate", "unknown", "wrong_population", "fake_complete"])
def test_research_ci_rejects_invalid_frozen_matrix(tmp_path, kind):
    _write_fixture(tmp_path)
    run = tmp_path / "runs" / "24_miracle" / "miracle_hl" / "research-001"
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if kind == "duplicate":
        summary["benchmark_results"][1] = dict(summary["benchmark_results"][0])
    elif kind == "unknown":
        summary["benchmark_results"][0]["case_id"] = "unknown"
    elif kind == "wrong_population":
        summary["population"]["test"] = ["rank01", "rank10", "rank16"]
    else:
        summary["evaluation_status"] = "complete"
        summary["benchmark_results"][0]["status"] = "incomplete"
    with pytest.raises(ValueError):
        _derive_miracle(summary, [])


def test_complete_summary_accepts_recomputed_strict_complete_kl():
    research = _derive_miracle(_complete_summary(), [_complete_kl_event()])
    assert research["evaluation_status"] == "complete"
    assert research["kl_history"][0]["trajectory_kl_episode"] == pytest.approx(
        LOCAL_KL
    )


def _write_non_miracle_run(root: Path, *, research=True):
    run = root / "runs" / "chess" / "classic_agent" / "chess-001"
    run.mkdir(parents=True)
    (run / "run.toml").write_text(
        '[run]\nrun_id="chess-001"\ngame="chess"\nagent="classic_agent"\ntype="eval"\n',
        encoding="utf-8",
    )
    summary = {
        "run_id": "chess-001",
        "game": "chess",
        "agent": "classic_agent",
        "elo_history": [{"step": 1, "elo": 1510}],
        "h2h": {"baseline": {"wins": 2, "losses": 1}},
    }
    if research:
        summary.update({
            "evaluation_status": "complete",
            "benchmark_version": "chess-benchmark-v3",
            "population": {"test": ["stockfish-level-4"]},
            "benchmark_results": [
                {"case_id": "chess-case-1", "status": "complete", "result": "win"}
            ],
            "benchmark_score": 0.75,
        })
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run


def _aggregate(root: Path):
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "aggregate.py"),
            "--data-dir",
            str(root),
            "--output",
            str(root / "registry.toml"),
        ],
        check=True,
    )


def test_non_miracle_research_fields_are_not_validated_as_24_miracle(tmp_path):
    _write_non_miracle_run(tmp_path, research=True)
    _aggregate(tmp_path)
    entry = _load_report_builder().load_registry(tmp_path)[0]
    run = _load_report_builder().load_run(tmp_path, entry)
    assert run.game == "chess"
    assert run.research["benchmark_version"] == "chess-benchmark-v3"
    assert run.research["population"] == {"test": ["stockfish-level-4"]}
    assert run.research["benchmark_results"][0]["case_id"] == "chess-case-1"


def test_non_research_legacy_non_miracle_run_keeps_old_report_data(tmp_path):
    _write_non_miracle_run(tmp_path, research=False)
    _aggregate(tmp_path)
    entry = _load_report_builder().load_registry(tmp_path)[0]
    run = _load_report_builder().load_run(tmp_path, entry)
    assert run.elo_history == [{"step": 1, "elo": 1510}]
    assert run.h2h == {"baseline": {"wins": 2, "losses": 1}}
    assert run.research["benchmark_version"] is None


def test_site_build_isolates_mixed_miracle_and_non_miracle_runs(tmp_path):
    _write_fixture(tmp_path, evaluation_status="incomplete")
    _write_non_miracle_run(tmp_path, research=True)
    _aggregate(tmp_path)
    output = tmp_path / "_site"
    _load_report_builder().build_site(tmp_path, output)
    data = json.loads((output / "data.json").read_text(encoding="utf-8"))
    by_game = {item["game"]: item for item in data["runs"]}
    assert by_game["24_miracle"]["research"]["case_coverage"]["total"] == 72
    assert by_game["chess"]["research"]["benchmark_version"] == "chess-benchmark-v3"
    assert (output / "24_miracle" / "miracle_hl" / "index.html").is_file()
    assert (output / "chess" / "classic_agent" / "index.html").is_file()
    chess_html = (output / "chess" / "classic_agent" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "Benchmark cases" in chess_html
    assert "Frozen benchmark cases" not in chess_html


def test_results_pins_the_official_miracle_benchmark_version():
    assert _load_report_builder().BENCHMARK_VERSION == "24m-frozen-v1"


@pytest.mark.parametrize("version", [None, "", "unknown-version"])
def test_complete_miracle_summary_requires_official_benchmark_version(version):
    summary = _complete_summary()
    if version is None:
        summary.pop("benchmark_version")
    else:
        summary["benchmark_version"] = version
    with pytest.raises(ValueError, match="benchmark_version"):
        _derive_miracle(summary, [_complete_kl_event()])


@pytest.mark.parametrize("mutation", [
    lambda case: case.pop("result"),
    lambda case: case.update(result="error"),
    lambda case: case.update(result="unexpected"),
])
def test_complete_miracle_case_requires_real_terminal_result(mutation):
    summary = _complete_summary()
    mutation(summary["benchmark_results"][0])
    with pytest.raises(ValueError, match="result"):
        _derive_miracle(summary, [_complete_kl_event()])


def test_complete_miracle_case_status_fields_must_agree():
    summary = _complete_summary()
    summary["benchmark_results"][0]["evaluation_status"] = "failed"
    with pytest.raises(ValueError, match="status fields disagree"):
        _derive_miracle(summary, [_complete_kl_event()])


def test_complete_miracle_matrix_cannot_omit_all_terminal_results():
    summary = _complete_summary()
    for case in summary["benchmark_results"]:
        case.pop("result")
    with pytest.raises(ValueError, match="result"):
        _derive_miracle(summary, [_complete_kl_event()])


@pytest.mark.parametrize("episode", [None, "1", False, True, 1.0, 0, -1])
def test_policy_kl_episode_is_required_strict_positive_integer(episode):
    summary = _complete_summary()
    summary["evaluation_status"] = "incomplete"
    event = {"event_type": "policy_kl_trace", "measurement_status": "incomplete"}
    if episode is not None:
        event["episode"] = episode
    with pytest.raises(ValueError, match="episode"):
        _derive_miracle(summary, [event])


@pytest.mark.parametrize("episodes", [[1, 1], [2, 1]])
def test_policy_kl_episode_identity_is_unique_and_strictly_increasing(episodes):
    summary = _complete_summary()
    summary["evaluation_status"] = "incomplete"
    events = [
        {
            "event_type": "policy_kl_trace",
            "episode": episode,
            "measurement_status": status,
        }
        for episode, status in zip(episodes, ("incomplete", "failed"))
    ]
    with pytest.raises(ValueError, match="episode"):
        _derive_miracle(summary, events)


def test_complete_incomplete_and_failed_kl_keep_real_episode_identities():
    summary = _complete_summary()
    summary["evaluation_status"] = "incomplete"
    events = [
        _complete_kl_event(),
        {"event_type": "policy_kl_trace", "episode": 2, "measurement_status": "incomplete"},
        {"event_type": "policy_kl_trace", "episode": 3, "measurement_status": "failed"},
    ]
    research = _derive_miracle(summary, events)
    assert [point["episode"] for point in research["kl_history"]] == [1, 2, 3]


def _complete_run(root: Path):
    _write_fixture(root, evaluation_status="complete")
    run = root / "runs" / "24_miracle" / "miracle_hl" / "research-001"
    (run / "events.jsonl").write_text(
        json.dumps(_complete_kl_event()) + "\n", encoding="utf-8"
    )
    return run


def _read_summary(run: Path):
    return json.loads((run / "summary.json").read_text(encoding="utf-8"))


def _write_summary(run: Path, summary):
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _read_manifest(run: Path):
    return json.loads((run / "research_manifest.json").read_text(encoding="utf-8"))


def _write_manifest(run: Path, manifest, *, sync_summary_sha=True):
    payload = _canonical_manifest_bytes(manifest)
    (run / "research_manifest.json").write_bytes(payload)
    if sync_summary_sha:
        summary = _read_summary(run)
        summary["research_manifest_sha256"] = hashlib.sha256(payload).hexdigest()
        _write_summary(run, summary)


def _load_complete_run(root: Path, *, approved=True):
    run = root / "runs" / "24_miracle" / "miracle_hl" / "research-001"
    report_builder = _load_report_builder()
    entry = {
        "run_id": "research-001",
        "game": "24_miracle",
        "agent": "miracle_hl",
        "type": "rule_iter",
        "path": run.relative_to(root).as_posix(),
    }
    if not approved:
        return report_builder.load_run(root, entry)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            report_builder,
            "APPROVED_MIRACLE_MANIFESTS",
            _test_only_approval(),
        )
        return report_builder.load_run(root, entry)


def test_complete_summary_requires_research_manifest_reference(tmp_path):
    run = _complete_run(tmp_path)
    summary = _read_summary(run)
    summary.pop("research_manifest_sha256")
    _write_summary(run, summary)
    with pytest.raises(ValueError, match="research_manifest_sha256"):
        _load_complete_run(tmp_path)


def test_complete_summary_rejects_missing_manifest_file(tmp_path):
    run = _complete_run(tmp_path)
    (run / "research_manifest.json").unlink()
    with pytest.raises(ValueError, match="research_manifest.json"):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize("payload", [b"{not-json", b"[]", b'"text"', b"\xff"])
def test_research_manifest_requires_strict_utf8_json_object(tmp_path, payload):
    run = _complete_run(tmp_path)
    (run / "research_manifest.json").write_bytes(payload)
    summary = _read_summary(run)
    summary["research_manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    _write_summary(run, summary)
    with pytest.raises(ValueError, match="research_manifest.json"):
        _load_complete_run(tmp_path)


def test_complete_summary_rejects_manifest_sha_mismatch(tmp_path):
    run = _complete_run(tmp_path)
    summary = _read_summary(run)
    summary["research_manifest_sha256"] = "0" * 64
    _write_summary(run, summary)
    with pytest.raises(ValueError, match="SHA-256"):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize("version", [None, "", "wrong-protocol"])
def test_complete_summary_requires_official_protocol_version(tmp_path, version):
    run = _complete_run(tmp_path)
    summary = _read_summary(run)
    if version is None:
        summary.pop("protocol_version")
    else:
        summary["protocol_version"] = version
    _write_summary(run, summary)
    with pytest.raises(ValueError, match="protocol_version"):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("manifest_schema_version", "wrong-schema"),
        ("protocol_version", "wrong-protocol"),
        ("benchmark_version", "wrong-benchmark"),
    ],
)
def test_complete_summary_versions_must_match_manifest(tmp_path, field, value):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    manifest[field] = value
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match=field):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize("delta", [-1, 1])
def test_manifest_requires_exactly_72_cases(tmp_path, delta):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    if delta < 0:
        manifest["frozen_test"]["cases"].pop()
    else:
        manifest["frozen_test"]["cases"].append(
            dict(manifest["frozen_test"]["cases"][0])
        )
    manifest["frozen_test"]["case_count"] += delta
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match="72"):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize("kind", ["duplicate", "unknown"])
def test_manifest_rejects_duplicate_or_unknown_case(tmp_path, kind):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    if kind == "duplicate":
        manifest["frozen_test"]["cases"][1] = dict(
            manifest["frozen_test"]["cases"][0]
        )
    else:
        manifest["frozen_test"]["cases"][0]["case_id"] = "unknown"
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match="case"):
        _load_complete_run(tmp_path)


def test_manifest_population_must_match_frozen_summary(tmp_path):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    manifest["population"]["test"] = ["rank01", "rank10", "rank16"]
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match="population"):
        _load_complete_run(tmp_path)


def test_complete_result_requires_seed_bundle(tmp_path):
    run = _complete_run(tmp_path)
    summary = _read_summary(run)
    summary["benchmark_results"][0].pop("seeds")
    _write_summary(run, summary)
    with pytest.raises(ValueError, match="seed"):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize(
    "seed_name", ["logic_seed", "evaluated_agent_seed", "opponent_seed"]
)
def test_complete_result_requires_every_seed(tmp_path, seed_name):
    run = _complete_run(tmp_path)
    summary = _read_summary(run)
    summary["benchmark_results"][0]["seeds"].pop(seed_name)
    _write_summary(run, summary)
    with pytest.raises(ValueError, match=seed_name):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize("value", [False, True, 1.0, "1", -1, SEED_MAX + 1])
@pytest.mark.parametrize(
    "seed_name", ["logic_seed", "evaluated_agent_seed", "opponent_seed"]
)
def test_complete_result_seed_is_strict_bounded_integer(
    tmp_path, seed_name, value
):
    run = _complete_run(tmp_path)
    summary = _read_summary(run)
    summary["benchmark_results"][0]["seeds"][seed_name] = value
    _write_summary(run, summary)
    with pytest.raises(ValueError, match=seed_name):
        _load_complete_run(tmp_path)


def test_complete_result_seeds_must_equal_manifest_case(tmp_path):
    run = _complete_run(tmp_path)
    summary = _read_summary(run)
    summary["benchmark_results"][0]["seeds"]["logic_seed"] += 1
    _write_summary(run, summary)
    with pytest.raises(ValueError, match="manifest"):
        _load_complete_run(tmp_path)


def test_complete_rejects_manifest_without_authoritative_ready(tmp_path):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    manifest["status"] = "BLOCKED_NOT_AUTHORITATIVE"
    manifest["frozen_test"]["authoritative_ready"] = False
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match="authoritative_ready"):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize("opponent", TEST)
def test_complete_rejects_unqualified_test_opponent(tmp_path, opponent):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    manifest["frozen_test"]["determinism_audit"][opponent]["qualified"] = False
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match=opponent):
        _load_complete_run(tmp_path)


def test_complete_rejects_nonempty_manifest_blockers(tmp_path):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    manifest["frozen_test"]["blockers"] = ["fake unresolved blocker"]
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match="blockers"):
        _load_complete_run(tmp_path)


def test_fake_only_future_qualified_manifest_allows_complete(tmp_path):
    _complete_run(tmp_path)
    loaded = _load_complete_run(tmp_path)
    assert loaded.research["evaluation_status"] == "complete"
    assert loaded.research["authoritative_ready"] is True
    assert loaded.research["manifest_approved"] is True
    assert loaded.research["randomness_status"] == "verified-ready"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evaluated_agent_camp", False),
        ("evaluated_agent_camp", 0.0),
        ("evaluated_agent_camp", "0"),
        ("map_type", True),
        ("map_type", 1.0),
        ("map_type", "1"),
        ("day_time", False),
        ("day_time", 0.0),
        ("day_time", "0"),
        ("repeat", True),
        ("repeat", 1.0),
        ("repeat", "1"),
        ("repeat", 0),
        ("repeat", -1),
    ],
)
def test_frozen_result_identity_rejects_weak_integer_types(tmp_path, field, value):
    run = _complete_run(tmp_path)
    summary = _read_summary(run)
    summary["benchmark_results"][0][field] = value
    _write_summary(run, summary)
    with pytest.raises(ValueError, match=field):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evaluated_agent_camp", False),
        ("evaluated_agent_camp", 0.0),
        ("map_type", True),
        ("map_type", 1.0),
        ("day_time", False),
        ("day_time", "0"),
        ("repeat", True),
        ("repeat", 1.0),
    ],
)
def test_manifest_case_identity_rejects_weak_integer_types(
    tmp_path, field, value
):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    manifest["frozen_test"]["cases"][0][field] = value
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match=field):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize("value", [False, 1.0, "1", -1, SEED_MAX + 1])
def test_manifest_case_seed_is_strict_bounded_integer(tmp_path, value):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    manifest["frozen_test"]["cases"][0]["seeds"]["logic_seed"] = value
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match="logic_seed"):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize("step", [True, False, 1.0, "1", 0, -1])
def test_kl_decision_step_rejects_weak_integer_types(tmp_path, step):
    run = _complete_run(tmp_path)
    events = _complete_kl_event()
    events["decisions"][0]["decision_step"] = step
    (run / "events.jsonl").write_text(json.dumps(events) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="decision_step"):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize("steps", [[1, 1], [2, 1]])
def test_kl_decision_steps_reject_duplicates_and_disorder(tmp_path, steps):
    run = _complete_run(tmp_path)
    event = _complete_kl_event(decisions=[_decision(steps[0]), _decision(steps[1])])
    (run / "events.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="decision_step"):
        _load_complete_run(tmp_path)


def test_blocked_manifest_page_is_never_displayed_as_ready(tmp_path):
    run = _complete_run(tmp_path)
    summary = _read_summary(run)
    summary["evaluation_status"] = "incomplete"
    _write_summary(run, summary)
    manifest = _read_manifest(run)
    manifest["status"] = "BLOCKED_NOT_AUTHORITATIVE"
    manifest["frozen_test"]["authoritative_ready"] = False
    manifest["frozen_test"]["determinism_audit"]["rank02"]["qualified"] = False
    manifest["frozen_test"]["blockers"] = ["fake blocker"]
    _write_manifest(run, manifest)
    _aggregate(tmp_path)
    output = tmp_path / "_site"
    _load_report_builder().build_site(tmp_path, output)
    data = json.loads((output / "data.json").read_text(encoding="utf-8"))
    research = data["runs"][0]["research"]
    assert research["authoritative_ready"] is False
    assert research["randomness_status"] == "blocked"
    html = (output / "24_miracle" / "miracle_hl" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "blocked" in html.lower()


def test_incomplete_run_with_missing_manifest_displays_blocked_not_ready(tmp_path):
    run = _write_fixture(tmp_path, evaluation_status="incomplete")
    (run / "research_manifest.json").unlink()
    summary = _read_summary(run)
    summary.pop("research_manifest_sha256")
    _write_summary(run, summary)
    _aggregate(tmp_path)
    output = tmp_path / "_site"
    _load_report_builder().build_site(tmp_path, output)
    data = json.loads((output / "data.json").read_text(encoding="utf-8"))
    research = data["runs"][0]["research"]
    assert research["research_manifest_sha256"] is None
    assert research["authoritative_ready"] is False
    assert research["randomness_status"] == "blocked"
    assert research["manifest_status"] == "missing"
    html = (output / "24_miracle" / "miracle_hl" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "Authoritative readiness" in html
    assert "blocked" in html.lower()


def _test_only_approval(manifest=None):
    manifest = _qualified_manifest() if manifest is None else manifest
    return {BENCHMARK_VERSION: frozenset({_manifest_sha(manifest)})}


def test_self_signed_fake_qualified_manifest_is_rejected_without_approval(tmp_path):
    _complete_run(tmp_path)
    with pytest.raises(ValueError, match="approved"):
        _load_complete_run(tmp_path, approved=False)


def test_run_owned_digest_cannot_create_its_own_approval(tmp_path):
    run = _complete_run(tmp_path)
    summary = _read_summary(run)
    assert summary["research_manifest_sha256"] == _manifest_sha(
        _qualified_manifest()
    )
    with pytest.raises(ValueError, match="approved"):
        _load_complete_run(tmp_path, approved=False)


def test_test_only_monkeypatched_approved_digest_allows_complete(
    tmp_path, monkeypatch
):
    _complete_run(tmp_path)
    report_builder = _load_report_builder()
    monkeypatch.setattr(
        report_builder,
        "APPROVED_MIRACLE_MANIFESTS",
        _test_only_approval(),
    )
    loaded = report_builder.load_run(
        tmp_path,
        {
            "run_id": "research-001",
            "game": "24_miracle",
            "agent": "miracle_hl",
            "type": "rule_iter",
            "path": "runs/24_miracle/miracle_hl/research-001",
        },
    )
    assert loaded.research["authoritative_ready"] is True
    assert loaded.research["manifest_approved"] is True
    assert loaded.research["randomness_status"] == "verified-ready"


def test_production_allowlist_contains_no_fake_or_blocked_digest():
    report_builder = _load_report_builder()
    approved = report_builder.APPROVED_MIRACLE_MANIFESTS
    assert approved == {BENCHMARK_VERSION: frozenset()}
    assert _manifest_sha(_qualified_manifest()) not in approved[BENCHMARK_VERSION]
    assert (
        "0eaa88a77ff215381f5058024cc0028b2cffe195094c2a4d2b86795e189ad9d0"
        not in approved[BENCHMARK_VERSION]
    )


def test_approved_digest_still_rejects_internal_blocked_manifest(
    tmp_path, monkeypatch
):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    manifest["status"] = "BLOCKED_NOT_AUTHORITATIVE"
    manifest["frozen_test"]["authoritative_ready"] = False
    manifest["frozen_test"]["determinism_audit"]["rank02"]["qualified"] = False
    manifest["frozen_test"]["blockers"] = ["still blocked"]
    _write_manifest(run, manifest)
    report_builder = _load_report_builder()
    monkeypatch.setattr(
        report_builder,
        "APPROVED_MIRACLE_MANIFESTS",
        _test_only_approval(manifest),
    )
    with pytest.raises(ValueError, match="authoritative_ready"):
        report_builder.load_run(
            tmp_path,
            {
                "run_id": "research-001",
                "game": "24_miracle",
                "agent": "miracle_hl",
                "type": "rule_iter",
                "path": "runs/24_miracle/miracle_hl/research-001",
            },
        )


def test_internally_ready_unapproved_manifest_page_is_not_verified_ready(tmp_path):
    _write_fixture(tmp_path, evaluation_status="incomplete")
    _aggregate(tmp_path)
    output = tmp_path / "_site"
    _load_report_builder().build_site(tmp_path, output)
    data = json.loads((output / "data.json").read_text(encoding="utf-8"))
    research = data["runs"][0]["research"]
    assert research["manifest_declared_ready"] is True
    assert research["manifest_approved"] is False
    assert research["authoritative_ready"] is False
    assert research["randomness_status"] == "unapproved"
    html = (output / "24_miracle" / "miracle_hl" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "unapproved" in html.lower()
    assert "verified-ready" not in html.lower()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("location", ["top", "nested"])
def test_manifest_loader_rejects_nonstandard_json_numbers(
    tmp_path, location, value
):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    if location == "top":
        manifest["nonstandard"] = value
    else:
        manifest["fixture_extension"] = {"nonstandard": value}
    payload = _canonical_manifest_bytes(manifest)
    (run / "research_manifest.json").write_bytes(payload)
    summary = _read_summary(run)
    summary["research_manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    _write_summary(run, summary)
    with pytest.raises(ValueError, match="research_manifest.json"):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize("summary_value", [[], "text", 7, None])
def test_load_run_requires_summary_top_level_object(tmp_path, summary_value):
    run = _complete_run(tmp_path)
    (run / "summary.json").write_text(
        json.dumps(summary_value), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="summary.json.*object"):
        _load_complete_run(tmp_path)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("trajectory_kl", "epsilon", 0.1),
        ("trajectory_kl", "direction", "old||new"),
        ("trajectory_kl", "rollout_source", "old_policy"),
        ("trajectory_kl", "decision_change_rate", "collected"),
        ("optimization_class", "name", "gradient_learning"),
        ("optimization_class", "criterion", "allows_gradient_updates"),
    ],
)
def test_manifest_rejects_tampered_protocol_content(
    tmp_path, section, field, value
):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    manifest[section][field] = value
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match=section):
        _load_complete_run(tmp_path)


def test_manifest_rejects_tampered_case_definition(tmp_path):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    manifest["frozen_test"]["case_definition"] = ["case_id"]
    _write_manifest(run, manifest)
    with pytest.raises(ValueError, match="case_definition"):
        _load_complete_run(tmp_path)


def test_production_report_api_exposes_no_manifest_approval_override():
    report_builder = _load_report_builder()
    for function_name in (
        "_validate_research_manifest",
        "_validate_research_summary",
        "_derive_research",
        "load_run",
        "build_site",
    ):
        signature = inspect.signature(getattr(report_builder, function_name))
        assert "approved_manifests" not in signature.parameters


def test_known_blocked_digest_overrides_conflicting_test_approval(
    tmp_path, monkeypatch
):
    run = _complete_run(tmp_path)
    manifest = _read_manifest(run)
    digest = _manifest_sha(manifest)
    report_builder = _load_report_builder()
    monkeypatch.setattr(
        report_builder,
        "APPROVED_MIRACLE_MANIFESTS",
        {BENCHMARK_VERSION: frozenset({digest})},
    )
    monkeypatch.setattr(
        report_builder,
        "KNOWN_BLOCKED_MIRACLE_MANIFESTS",
        {BENCHMARK_VERSION: frozenset({digest})},
    )

    with pytest.raises(ValueError, match="known-blocked"):
        report_builder.load_run(
            tmp_path,
            {
                "run_id": "research-001",
                "game": "24_miracle",
                "agent": "miracle_hl",
                "type": "rule_iter",
                "path": run.relative_to(tmp_path).as_posix(),
            },
        )


def test_known_blocked_conflict_page_is_blocked_not_approved(
    tmp_path, monkeypatch
):
    run = _write_fixture(tmp_path, evaluation_status="incomplete")
    manifest = _read_manifest(run)
    digest = _manifest_sha(manifest)
    _aggregate(tmp_path)
    report_builder = _load_report_builder()
    monkeypatch.setattr(
        report_builder,
        "APPROVED_MIRACLE_MANIFESTS",
        {BENCHMARK_VERSION: frozenset({digest})},
    )
    monkeypatch.setattr(
        report_builder,
        "KNOWN_BLOCKED_MIRACLE_MANIFESTS",
        {BENCHMARK_VERSION: frozenset({digest})},
    )

    output = tmp_path / "_site"
    report_builder.build_site(tmp_path, output)
    data = json.loads((output / "data.json").read_text(encoding="utf-8"))
    research = data["runs"][0]["research"]
    assert research["manifest_approved"] is False
    assert research["manifest_approval_status"] == "known-blocked"
    assert research["authoritative_ready"] is False
    assert research["randomness_status"] == "blocked"
    html = (output / "24_miracle" / "miracle_hl" / "index.html").read_text(
        encoding="utf-8"
    ).lower()
    assert "known-blocked" in html
    assert "verified-ready" not in html
    assert ">approved<" not in html
