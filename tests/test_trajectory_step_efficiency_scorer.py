"""Unit tests for trajectory-step-efficiency-scorer."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from trajectory_step_efficiency_scorer import (
    TrajectoryPolicy,
    TrajectoryStep,
    TrajectoryValidationError,
    canonicalize_args,
    score_trajectory,
    steps_from_dicts,
)
from trajectory_step_efficiency_scorer.cli import main as cli_main


class TestTrajectoryStepEfficiencyScorer(unittest.TestCase):
    def test_optimal_trajectory_scores_100(self) -> None:
        steps = [
            TrajectoryStep(1, "tool", "read", {"a": 1, "b": 2}, state_hash="s1", tokens_in=100, tokens_out=50),
            TrajectoryStep(2, "tool", "edit", {"a": 1}, state_hash="s2", tokens_in=200, tokens_out=80),
            TrajectoryStep(3, "tool", "test", {}, state_hash="s3", tokens_in=150, tokens_out=40),
        ]
        rep = score_trajectory(steps, optimal_steps=3)
        self.assertEqual(rep.efficiency_score, 100.0)
        self.assertEqual(rep.grade, "A")
        self.assertEqual(rep.optimal_path_efficiency, 1.0)
        self.assertEqual(rep.token_efficiency_ratio, 1.0)
        self.assertEqual(rep.findings, ())

    def test_detects_canonical_duplicate_calls(self) -> None:
        self.assertEqual(canonicalize_args({"b": 2, "a": 1}), canonicalize_args({"a": 1, "b": 2}))
        steps = [
            TrajectoryStep(1, "tool", "search", {"q": "x", "limit": 5}, state_hash="s1", tokens_in=100, tokens_out=50),
            TrajectoryStep(2, "tool", "search", {"limit": 5, "q": "x"}, state_hash="s1", tokens_in=100, tokens_out=50),
        ]
        rep = score_trajectory(steps, optimal_steps=1)
        self.assertEqual(rep.redundant_call_count, 1)
        self.assertIn("DUPLICATE_TOOL_CALL", {f.code for f in rep.findings})
        self.assertEqual(rep.wasted_tokens, 150)

    def test_detects_retry_loop_and_error_steps(self) -> None:
        steps = [
            TrajectoryStep(1, "tool", "api_call", {"id": 1}, state_hash="s1", status="error", tokens_in=50, tokens_out=10),
            TrajectoryStep(2, "tool", "api_call", {"id": 1}, state_hash="s1", status="error", tokens_in=50, tokens_out=10),
            TrajectoryStep(3, "tool", "api_call", {"id": 1}, state_hash="s1", status="ok", tokens_in=50, tokens_out=20),
        ]
        rep = score_trajectory(steps, optimal_steps=1, policy=TrajectoryPolicy(max_consecutive_retries=2))
        self.assertEqual(rep.retry_loop_count, 1)
        self.assertEqual(rep.error_step_count, 2)
        self.assertIn("RETRY_LOOP", {f.code for f in rep.findings})

    def test_detects_state_backtrack_and_periodic_cycle(self) -> None:
        steps = [
            TrajectoryStep(1, "tool", "open_a", {}, state_hash="A", tokens_in=100, tokens_out=20),
            TrajectoryStep(2, "tool", "open_b", {}, state_hash="B", tokens_in=100, tokens_out=20),
            TrajectoryStep(3, "tool", "open_a", {}, state_hash="A", tokens_in=100, tokens_out=20),
            TrajectoryStep(4, "tool", "open_b", {}, state_hash="B", tokens_in=100, tokens_out=20),
        ]
        rep = score_trajectory(steps, optimal_steps=2)
        self.assertGreaterEqual(rep.backtrack_count, 1)
        self.assertEqual(rep.cycle_count, 1)
        codes = {f.code for f in rep.findings}
        self.assertIn("STATE_BACKTRACK", codes)
        self.assertIn("PERIODIC_CYCLE", codes)

    def test_empty_and_invalid_inputs(self) -> None:
        empty = score_trajectory([])
        self.assertEqual(empty.total_steps, 0)
        self.assertEqual(empty.efficiency_score, 100.0)
        with self.assertRaises(TrajectoryValidationError):
            score_trajectory([], optimal_steps=-1)
        with self.assertRaises(TrajectoryValidationError):
            steps_from_dicts("not-a-list")  # type: ignore[arg-type]

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        demo_out = json.loads(buf.getvalue())
        self.assertTrue(demo_out["demo"])
        self.assertEqual(len(demo_out["results"]), 2)
        self.assertGreater(
            demo_out["results"][0]["report"]["efficiency_score"],
            demo_out["results"][1]["report"]["efficiency_score"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "traj.json"
            p.write_text(
                json.dumps({
                    "optimal_steps": 2,
                    "steps": [
                        {"step_id": 1, "tool_name": "ls", "args": {}, "state_hash": "s1", "tokens_in": 50, "tokens_out": 20},
                        {"step_id": 2, "tool_name": "cat", "args": {"f": "a"}, "state_hash": "s2", "tokens_in": 80, "tokens_out": 30},
                    ],
                }),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc_in = cli_main(["--input", str(p)])
            self.assertEqual(rc_in, 0)
            self.assertEqual(json.loads(out.getvalue())["grade"], "A")
