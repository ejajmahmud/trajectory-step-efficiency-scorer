"""CLI entrypoint for trajectory-step-efficiency-scorer."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import TrajectoryPolicy, TrajectoryValidationError, score_trajectory, steps_from_dicts


def _demo_cases() -> List[Dict[str, Any]]:
    optimal = [
        {"step_id": 1, "tool_name": "search_repo", "args": {"q": "auth"}, "state_hash": "s1", "status": "ok", "tokens_in": 200, "tokens_out": 60, "latency_ms": 110},
        {"step_id": 2, "tool_name": "edit_file", "args": {"path": "auth.py"}, "state_hash": "s2", "status": "ok", "tokens_in": 350, "tokens_out": 120, "latency_ms": 180},
        {"step_id": 3, "tool_name": "run_tests", "args": {"target": "test_auth.py"}, "state_hash": "s3", "status": "ok", "tokens_in": 210, "tokens_out": 70, "latency_ms": 240},
    ]
    thrashing = [
        {"step_id": 1, "tool_name": "read_file", "args": {"path": "cfg.py"}, "state_hash": "s1", "status": "ok", "tokens_in": 300, "tokens_out": 80, "latency_ms": 90},
        {"step_id": 2, "tool_name": "read_file", "args": {"path": "cfg.py"}, "state_hash": "s1", "status": "ok", "tokens_in": 300, "tokens_out": 80, "latency_ms": 85},
        {"step_id": 3, "tool_name": "patch", "args": {"line": 12}, "state_hash": "s2", "status": "error", "tokens_in": 400, "tokens_out": 50, "latency_ms": 120},
        {"step_id": 4, "tool_name": "patch", "args": {"line": 12}, "state_hash": "s2", "status": "error", "tokens_in": 400, "tokens_out": 50, "latency_ms": 120},
        {"step_id": 5, "tool_name": "patch", "args": {"line": 12}, "state_hash": "s2", "status": "ok", "tokens_in": 400, "tokens_out": 90, "latency_ms": 130},
        {"step_id": 6, "tool_name": "checkout", "args": {"ref": "HEAD"}, "state_hash": "s1", "status": "ok", "tokens_in": 220, "tokens_out": 40, "latency_ms": 70},
    ]
    return [
        {"label": "optimal_linear_run", "steps": optimal, "optimal_steps": 3},
        {"label": "thrashing_retry_backtrack", "steps": thrashing, "optimal_steps": 3},
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="trajectory-step-efficiency-scorer", description="Score agent trajectories for step and token efficiency.")
    parser.add_argument("--demo", action="store_true", help="Run built-in optimal vs thrashing trajectory scenarios")
    parser.add_argument("--input", type=str, help="Path to JSON file with {steps: [...], optimal_steps?: int}")
    parser.add_argument("--max-retries", type=int, default=2, help="Consecutive retry threshold before flagging loop")
    args = parser.parse_args(argv)

    try:
        policy = TrajectoryPolicy(max_consecutive_retries=args.max_retries)
    except TrajectoryValidationError as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    if args.demo:
        results = []
        for case in _demo_cases():
            rep = score_trajectory(steps_from_dicts(case["steps"]), optimal_steps=case["optimal_steps"], policy=policy)
            results.append({"case": case["label"], "report": rep.to_dict()})
        print(json.dumps({"demo": True, "results": results}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        steps = steps_from_dicts(payload["steps"])
        rep = score_trajectory(steps, optimal_steps=payload.get("optimal_steps"), policy=policy)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, TrajectoryValidationError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(rep.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
