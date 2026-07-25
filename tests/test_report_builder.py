import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from aggregate import find_runs  # noqa: E402
from report_builder import build_site, derive_research, load_run  # noqa: E402


class ResearchDashboardTests(unittest.TestCase):
    def _make_data(self, root: Path) -> None:
        run_dir = root / "runs" / "arena" / "rl-v1" / "run-1"
        run_dir.mkdir(parents=True)
        (root / "registry.toml").write_text(
            """[[runs]]
run_id = "run-1"
game = "arena"
agent = "rl-v1"
type = "eval"
path = "runs/arena/rl-v1/run-1"
created = "2026-07-23T08:00:00+00:00"

[runs.summary]
benchmark_score = 0.75
"""
        )
        (run_dir / "summary.json").write_text(json.dumps({
            "run_id": "run-1",
            "game": "arena",
            "agent": "rl-v1",
            "run_type": "eval",
            "created": "2026-07-23T08:00:00+00:00",
            "benchmark_score": 0.75,
            "raw_score": 0.5,
            "evo_score": 0.75,
            "gain": 0.25,
            "evaluation_status": "complete",
            "budget": {
                "learning_episodes": 8,
                "learning_env_steps": 64,
                "learning_coding_agent_acts": 2,
                "learning_total_tokens": 1200,
                "learning_time_s": 31.5,
                "total_episodes": 10,
            },
        }))
        events = [
            {"event_type": "coding_agent_act", "act_id": "a1", "version_after": "v1"},
            {"event_type": "act_evaluation", "act_id": "a1", "benchmark_score": 0.5},
            {"event_type": "policy_kl_trace", "episode": 1, "trace": [0.1, 0.3]},
            {"event_type": "coding_agent_act", "act_id": "a2", "version_after": "v2"},
            {"event_type": "act_evaluation", "act_id": "a2", "benchmark_score": 0.75},
            {
                "event_type": "policy_kl_trace",
                "episode": 2,
                "measurement_status": "incomplete",
                "trace": [0.2, None],
                "trajectory_kl_episode": 999.0,
                "mean_local_policy_kl": 999.0,
                "decision_steps": 2,
            },
            {
                "event_type": "policy_kl_trace",
                "episode": 3,
                "measurement_status": "complete",
                "trace": [0.25, 0.5],
                "trajectory_kl_episode": 999.0,
                "mean_local_policy_kl": 999.0,
                "decision_steps": 2,
            },
        ]
        (run_dir / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events)
        )

    def test_run_derives_research_series_from_summary_and_raw_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_data(root)
            entry = {
                "run_id": "run-1",
                "game": "arena",
                "agent": "rl-v1",
                "type": "eval",
                "path": "runs/arena/rl-v1/run-1",
                "summary": {},
            }
            run = load_run(root, entry)

            self.assertEqual(
                [
                    (point["x"], point["score"], point["act_id"])
                    for point in run.research["score_history"]
                ],
                [(1, 0.5, "a1"), (2, 0.75, "a2")],
            )
            self.assertEqual(
                [
                    (
                        point["episode"],
                        point["trajectory_kl_episode"],
                        point["mean_local_policy_kl"],
                        point["status"],
                    )
                    for point in run.research["ig_history"]
                ],
                [
                    (1, 0.4, 0.2, "complete"),
                    (2, None, None, "incomplete"),
                    (3, 0.75, 0.375, "complete"),
                ],
            )
            self.assertTrue(all(
                point["estimand"] == "legacy_unspecified"
                for point in run.research["ig_history"]
            ))
            self.assertAlmostEqual(run.research["auc_coding_agent_act"], 0.625)
            self.assertEqual(run.research["budget"]["learning_episodes"], 8)

    def test_build_renders_research_dashboard_and_inline_icon_sprite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "site"
            self._make_data(root)
            build_site(root, output)

            html = (output / "index.html").read_text()
            self.assertIn("Research CI", html)
            self.assertIn("Benchmark score", html)
            self.assertIn("Learning-only budget", html)
            self.assertIn("Policy change", html)
            self.assertIn("Trajectory KL", html)
            self.assertIn("Mean local policy KL", html)
            self.assertIn("nats / episode", html)
            self.assertIn("nats / decision", html)
            self.assertIn("legacy_unspecified", html)
            self.assertIn("missing", html)
            self.assertIn("AUC / act", html)
            self.assertNotIn("&#34;", html)
            self.assertNotIn("999.00", html)
            self.assertIn('id="icon-trophy"', html)
            self.assertIn('id="icon-spark"', html)
            self.assertIn("0.75", html)
            self.assertTrue((output / "data.json").exists())
            payload = json.loads((output / "data.json").read_text())
            self.assertEqual(
                payload["dashboard"]["ig_series"][0]["data"],
                [
                    {"x": 1, "y": 0.4},
                    {"x": 2, "y": None},
                    {"x": 3, "y": 0.75},
                ],
            )
            self.assertIn("spanGaps:false", (output / "assets" / "charts.js").read_text())

    def test_aggregate_preserves_research_summary_scalars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "arena" / "rl-v1" / "run-1"
            run_dir.mkdir(parents=True)
            (run_dir / "run.toml").write_text("[run]\ntype = \"eval\"\n")
            (run_dir / "summary.json").write_text(json.dumps({
                "run_type": "eval",
                "benchmark_score": 0.75,
                "raw_score": 0.5,
                "evo_score": 0.75,
                "gain": 0.25,
                "evaluation_status": "complete",
            }))

            records = find_runs(root)

            self.assertEqual(records[0]["summary"]["benchmark_score"], 0.75)
            self.assertEqual(records[0]["summary"]["gain"], 0.25)
            self.assertEqual(records[0]["summary"]["evaluation_status"], "complete")

    def test_research_derives_gain_from_raw_and_evolved_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "arena" / "rule-v2" / "run-2"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(json.dumps({
                "raw_score": 0.4,
                "evo_score": 0.7,
            }))
            run = load_run(root, {
                "run_id": "run-2", "game": "arena", "agent": "rule-v2",
                "type": "eval", "path": "runs/arena/rule-v2/run-2", "summary": {},
            })

            self.assertAlmostEqual(run.gain, 0.3)

    def test_incomplete_evaluation_remains_an_explicit_score_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "arena" / "rl-v3" / "run-3"
            run_dir.mkdir(parents=True)
            (run_dir / "events.jsonl").write_text(
                json.dumps({"event_type": "coding_agent_act", "act_id": "a1"}) + "\n"
                + json.dumps({
                    "event_type": "act_evaluation",
                    "act_id": "a1",
                    "evaluation_status": "incomplete",
                }) + "\n"
            )
            run = load_run(root, {
                "run_id": "run-3", "game": "arena", "agent": "rl-v3",
                "type": "eval", "path": "runs/arena/rl-v3/run-3", "summary": {},
            })

            point = run.research["score_history"][0]
            self.assertEqual(point["x"], 1)
            self.assertEqual(point["act_id"], "a1")
            self.assertIsNone(point["score"])
            self.assertEqual(point["status"], "incomplete")

    def test_report_keeps_per_case_results_and_separate_occupancy_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "arena" / "cc" / "run-4"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(json.dumps({
                "benchmark_score": 0.5,
                "benchmark_results": [
                    {"case_id": "case-weak", "outcome": "win", "valid": True},
                    {"case_id": "case-strong", "outcome": "loss", "valid": True},
                ],
            }))
            (run_dir / "events.jsonl").write_text("\n".join([
                json.dumps({"event_type": "coding_agent_act", "act_id": "a1"}),
                json.dumps({"event_type": "act_evaluation", "act_id": "a1", "score": 0.5,
                            "coding_agent_act": 1, "episode": 2, "env_step": 5,
                            "token": 100, "time_s": 1.5}),
                json.dumps({"event_type": "occupancy", "episode": 1,
                            "occupancy_shift": 0.25, "state_count": 3}),
                "{bad-json",
                json.dumps({"event_type": "future_v2", "event_id": "x", "run_id": "r"}),
            ]) + "\n")
            run = load_run(root, {
                "run_id": "run-4", "game": "arena", "agent": "cc", "type": "eval",
                "path": "runs/arena/cc/run-4", "summary": {},
            })
            output = root / "site"
            build_site(root, output)
            html = (output / "index.html").read_text()

            self.assertEqual(run.research["benchmark_results"][1]["case_id"], "case-strong")
            self.assertEqual(run.research["occupancy_history"][0]["shift"], 0.25)
            self.assertEqual(run.research["quality"]["malformed_lines"], 1)
            self.assertEqual(run.research["quality"]["unknown_event_types"], 1)
            self.assertIn("case-strong", html)
            self.assertIn("Quality diagnostics", html)

    def test_report_derives_named_auc_axes_from_budget_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "arena" / "rl" / "run-5"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(json.dumps({"benchmark_score": 1.0}))
            events = [
                {"event_type": "act_evaluation", "act_id": "a1", "score": 0.0,
                 "coding_agent_act": 0, "episode": 0, "env_step": 0,
                 "token": 0, "time_s": 0},
                {"event_type": "act_evaluation", "act_id": "a2", "score": 1.0,
                 "coding_agent_act": 2, "episode": 4, "env_step": 8,
                 "token": 20, "time_s": 2},
            ]
            (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
            run = load_run(root, {
                "run_id": "run-5", "game": "arena", "agent": "rl", "type": "eval",
                "path": "runs/arena/rl/run-5", "summary": {},
            })

            self.assertEqual(run.research["auc"]["auc_coding_agent_act"], 1.0)
            self.assertEqual(run.research["auc"]["auc_episode"], 2.0)
            self.assertEqual(run.research["auc"]["auc_env_step"], 4.0)
            self.assertEqual(run.research["auc"]["auc_token"], 10.0)
            self.assertEqual(run.research["auc"]["auc_time_s"], 1.0)

    def test_invalid_rich_policy_kl_events_remain_explicit_chart_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "arena" / "rl" / "run-kl"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(json.dumps({
                "run_id": "run-kl",
                "game": "arena",
                "agent": "rl",
                "benchmark_score": 0.5,
            }))
            events = [
                {"event_type": "policy_kl_trace", "episode": 1,
                 "trace": [0.1, 0.3]},
                {"event_type": "policy_kl_trace", "episode": 2,
                 "trace": ["0.1", 0.3]},
                {"event_type": "policy_kl_trace", "episode": 3,
                 "trace": [True, 0.3]},
                {"event_type": "policy_kl_trace", "episode": 4,
                 "measurement_status": "complete", "trace": [0.1, 0.3],
                 "decision_steps": 2, "decisions": "bad"},
                {"event_type": "policy_kl_trace", "episode": 5,
                 "measurement_status": "complete", "trace": [0.1, 0.3],
                 "decision_steps": 2, "decisions": None},
                {"event_type": "policy_kl_trace", "episode": 6,
                 "trace": [0.1, 0.3], "decision_steps": 2,
                 "decisions": [
                     {"local_policy_kl": 0.1},
                     {"local_policy_kl": 0.3},
                 ]},
                {"event_type": "policy_kl_trace", "episode": 7,
                 "measurement_status": "complete", "trace": [0.1, 0.3],
                 "decision_steps": 3},
                {"event_type": "policy_kl_trace", "episode": 8,
                 "measurement_status": "complete", "trace": [0.1, 0.3],
                 "decision_steps": 2,
                 "decisions": [{"local_policy_kl": 0.1}]},
                {"event_type": "policy_kl_trace", "episode": 9,
                 "measurement_status": "complete", "trace": [0.1, 0.3],
                 "decision_steps": 2,
                 "decisions": [
                     {"local_policy_kl": 0.1},
                     {"local_policy_kl": 0.2},
                 ]},
                {"event_type": "policy_kl_trace", "episode": 10,
                 "measurement_status": "quarantined", "trace": [0.1, 0.3],
                 "decision_steps": 2,
                 "decisions": [
                     {"local_policy_kl": 0.1},
                     {"local_policy_kl": 0.3},
                 ]},
                {"event_type": "policy_kl_trace", "episode": 11,
                 "measurement_status": "complete", "trace": [0.1, 0.3],
                 "decision_steps": 2,
                 "estimand": "epsilon_regularized_local_kl_sum_under_new_policy_occupancy",
                 "decisions": [
                     {"local_policy_kl": 0.1},
                     {"local_policy_kl": 0.3},
                 ]},
                {"event_type": "policy_kl_trace", "episode": 12,
                 "measurement_status": "complete", "trace": [0.1, 0.3],
                 "decisions": [
                     {"local_policy_kl": 0.1},
                     {"local_policy_kl": 0.3},
                 ]},
                {"event_type": "policy_kl_trace", "episode": 13,
                 "trace": [1e308, 1e308]},
                {"event_type": "policy_kl_trace", "episode": 14,
                 "trace": [10 ** 3999]},
            ]
            oversized_integer = "1" * 5001
            (run_dir / "events.jsonl").write_text(
                "\n".join(json.dumps(event) for event in events)
                + "\n"
                + (
                    '{"event_type":"policy_kl_trace","episode":15,"trace":['
                    + oversized_integer
                    + "]}\n"
                )
            )
            entry = {
                "run_id": "run-kl", "game": "arena", "agent": "rl",
                "type": "eval", "path": "runs/arena/rl/run-kl", "summary": {},
            }
            run = load_run(root, entry)
            output = root / "site"
            build_site(root, output)
            payload = json.loads((output / "data.json").read_text())
            html = (output / "index.html").read_text()

        self.assertAlmostEqual(
            run.research["ig_history"][0]["trajectory_kl_episode"],
            0.4,
        )
        self.assertEqual(run.research["ig_history"][0]["status"], "complete")
        self.assertEqual(run.research["quality"]["malformed_lines"], 1)
        for point in (
            run.research["ig_history"][1:10]
            + run.research["ig_history"][11:]
        ):
            with self.subTest(episode=point["episode"]):
                self.assertIsNone(point["trajectory_kl_episode"])
                self.assertIsNone(point["mean_local_policy_kl"])
                self.assertNotEqual(point["status"], "complete")
        self.assertAlmostEqual(
            run.research["ig_history"][10]["trajectory_kl_episode"],
            0.4,
        )
        self.assertEqual(run.research["ig_history"][10]["status"], "complete")
        self.assertEqual(
            [point["y"] for point in payload["dashboard"]["ig_series"][0]["data"]],
            [0.4] + [None] * 9 + [0.4, None, None, None],
        )
        self.assertGreaterEqual(html.count("missing"), 12)

    def test_score_history_preserves_all_explicit_axes_and_score_components(self):
        research = derive_research({}, {}, [
            {
                "event_type": "coding_agent_act",
                "act_id": "a1",
            },
            {
                "event_type": "act_evaluation",
                "act_id": "a1",
                "coding_agent_act": 1,
                "episode": 3,
                "env_step": 12,
                "token": 400,
                "time_s": 8.5,
                "raw_score": 0.25,
                "evo_score": 0.5,
                "evaluation_status": "complete",
            },
            {
                "event_type": "act_evaluation",
                "act_id": "a2",
                "coding_agent_act": 2,
                "score": 0.75,
            },
        ])

        first, second = research["score_history"]
        self.assertEqual(first["coding_agent_act"], 1)
        self.assertEqual(first["episode"], 3)
        self.assertEqual(first["env_step"], 12)
        self.assertEqual(first["token"], 400)
        self.assertEqual(first["time_s"], 8.5)
        self.assertEqual(first["raw"], 0.25)
        self.assertEqual(first["evo"], 0.5)
        self.assertEqual(first["gain"], 0.25)
        self.assertEqual(first["score"], 0.5)
        self.assertIsNone(second["episode"])
        self.assertIsNone(second["raw"])
        self.assertIsNone(second["gain"])

    def test_usage_and_resource_history_preserve_only_reported_finite_fields(self):
        research = derive_research({}, {}, [
            {
                "event_type": "coding_agent_act",
                "act_id": "a1",
                "provider": "codex",
                "status": "complete",
                "version_before": "v0",
                "version_after": "v1",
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
            {
                "event_type": "resource",
                "time_s": 3.0,
                "cpu_percent": float("inf"),
                "rss_mb": -1,
            },
        ])

        usage = research["coding_agent_history"][0]
        self.assertEqual(usage["coding_agent_act"], 1)
        self.assertEqual(usage["total_tokens"], 125)
        self.assertEqual(usage["tool_call_count"], 4)
        self.assertEqual(research["resource_history"][0]["cpu_percent"], 30.0)
        self.assertEqual(research["resource_history"][1]["cpu_percent"], 35.0)
        self.assertIsNone(research["resource_history"][0]["gpu_util"])
        self.assertIsNone(research["resource_history"][2]["cpu_percent"])
        self.assertIsNone(research["resource_history"][2]["rss_mb"])

    def test_rich_policy_kl_preserves_aligned_decisions_and_filter_dimensions(self):
        research = derive_research({}, {}, [{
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
        }])

        episode = research["ig_history"][0]
        self.assertEqual(episode["opponent_name"], "level-3")
        self.assertEqual(episode["seed"], 19)
        self.assertEqual(episode["player_id"], "blue")
        self.assertEqual(episode["decisions"][1]["decision_index"], 2)
        self.assertEqual(
            episode["decisions"][0]["new_probabilities"],
            [0.6, 0.4],
        )
        self.assertEqual(research["ig_filters"]["episodes"], [7])
        self.assertEqual(research["ig_filters"]["opponents"], ["level-3"])
        self.assertEqual(research["ig_filters"]["players"], ["blue"])
        self.assertEqual(research["ig_filters"]["statuses"], ["complete"])

    def test_build_generates_exact_run_detail_with_all_research_chart_contracts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_data(root)
            run_dir = root / "runs" / "arena" / "rl-v1" / "run-1"
            with (run_dir / "events.jsonl").open("a") as stream:
                for event in [
                    {
                        "event_type": "coding_agent_act",
                        "act_id": "a3",
                        "provider": "codex",
                        "tool_call_count": 2,
                        "total_tokens": 180,
                        "elapsed_time_s": 2.5,
                    },
                    {
                        "event_type": "act_evaluation",
                        "act_id": "a3",
                        "coding_agent_act": 3,
                        "episode": 9,
                        "env_step": 90,
                        "token": 1800,
                        "time_s": 40,
                        "raw_score": 0.5,
                        "evo_score": 0.8,
                    },
                    {
                        "event_type": "policy_kl_trace",
                        "episode": 4,
                        "opponent_name": "level-2",
                        "player_id": "red",
                        "measurement_status": "complete",
                        "decision_steps": 1,
                        "trace": [0.15],
                        "decisions": [{
                            "local_policy_kl": 0.15,
                            "selected_action_id": "push",
                            "legal_action_ids": ["hold", "push"],
                            "old_probabilities": [0.7, 0.3],
                            "new_probabilities": [0.4, 0.6],
                        }],
                    },
                    {
                        "event_type": "occupancy",
                        "episode": 4,
                        "occupancy_shift": 0.2,
                    },
                    {
                        "event_type": "resource",
                        "time_s": 2.0,
                        "cpu_percent": 35,
                        "rss_mb": 260,
                        "gpu_util": 40,
                    },
                ]:
                    stream.write(json.dumps(event) + "\n")

            output = root / "site"
            build_site(root, output)

            run_page = (
                output / "arena" / "rl-v1" / "runs" / "run-1" / "index.html"
            )
            self.assertTrue(run_page.exists())
            html = run_page.read_text()
            charts = (output / "assets" / "charts.js").read_text()
            self.assertIn("Run run-1", html)
            self.assertIn("Performance by budget axis", html)
            self.assertIn("Trajectory KL by episode", html)
            self.assertIn("Decision policy KL", html)
            self.assertIn("Occupancy shift", html)
            self.assertIn("Coding-agent usage", html)
            self.assertIn("Runtime resources", html)
            for axis in (
                "coding_agent_act", "episode", "env_step", "token", "time_s"
            ):
                self.assertIn(f'value="{axis}"', html)
            for control in (
                "episodeFilter", "opponentFilter", "playerFilter", "statusFilter"
            ):
                self.assertIn(f'id="{control}"', html)
            self.assertIn("multiAxisScore", charts)
            self.assertIn("episodeExplorer", charts)
            self.assertIn("distributionChart", charts)
            self.assertIn("spanGaps:false", charts)
            self.assertIn(
                "arena/rl-v1/runs/run-1/index.html",
                (output / "index.html").read_text(),
            )
            payload = json.loads((output / "data.json").read_text())
            research = payload["runs"][0]["research"]
            self.assertEqual(research["coding_agent_history"][2]["total_tokens"], 180)
            self.assertEqual(research["resource_history"][0]["gpu_util"], 40)
            self.assertNotIn("NaN", html)
            self.assertNotIn("Infinity", html)

    def test_legacy_summary_only_run_renders_explicit_research_empty_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "arena" / "legacy" / "summary-only"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(json.dumps({
                "run_id": "summary-only",
                "game": "arena",
                "agent": "legacy",
                "benchmark_score": 0.5,
                "evaluation_status": "complete",
            }))
            output = root / "site"

            build_site(root, output)

            run_page = (
                output
                / "arena"
                / "legacy"
                / "runs"
                / "summary-only"
                / "index.html"
            )
            self.assertTrue(run_page.exists())
            html = run_page.read_text()
            self.assertIn("50.0%", html)
            self.assertIn("No decision-level policy evidence", html)
            self.assertIn("No coding-agent usage events", html)
            self.assertIn("No runtime resource samples", html)
            self.assertIn("No occupancy observations", html)


if __name__ == "__main__":
    unittest.main()
