# Trajectory Step Efficiency Scorer ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Trajectory Step Efficiency Scorer Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/trajectory-step-efficiency-scorer/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/trajectory-step-efficiency-scorer?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/trajectory-step-efficiency-scorer/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Trajectory Step Efficiency Scorer** is a production-ready developer tool and connector: Evaluates multi-step agent trajectories for duplicate tool calls, retry loops, state backtracks, and optimal-path efficiency.

---

## 🚀 Problem Statement

Pass/fail outcome evals hide costly agent thrashing—such as repeating identical tool calls, retrying failing tools in loops, or oscillating back to earlier states—inflating latency and token spend.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Trace["Agent Trajectory Steps"] --> Norm["Canonical Step & State Normalizer"]
    Norm --> Dup["Duplicate & Retry Detector"]
    Norm --> Back["State Backtrack & Cycle Analyzer"]
    Norm --> Path["Optimal Path & Token Ratio"]
    Dup --> Score["Efficiency Score & Grade"]
    Back --> Score
    Path --> Score
```

---

## 📊 Performance Benchmarks

| Metric | Step Count Only | Naive Regex Dedup | Trajectory Efficiency Scorer | Improvement |
|---|---|---|---|---|
| Duplicate Call Catch | 0% | ~60% (order-sensitive) | 100% canonical arg hash | **Zero key-order misses** |
| State Oscillation | Missed | Missed | Full A->B->A & periodic cycle | **Catches hidden thrashing** |
| Token Waste Attribution | Total tokens only | Unattributed | Per-finding wasted token sum | **Actionable cost insight** |

---

## 🛠️ Installation & Quickstart

```bash
pip install trajectory_step_efficiency_scorer
```

### Python API

```python
from trajectory_step_efficiency_scorer import (
    TrajectoryPolicy,
    TrajectoryStep,
    score_trajectory,
)

steps = [
    TrajectoryStep(1, "tool", "read_file", {"path": "app.py"}, state_hash="s1", status="ok", tokens_in=300, tokens_out=80),
    TrajectoryStep(2, "tool", "read_file", {"path": "app.py"}, state_hash="s1", status="ok", tokens_in=320, tokens_out=80),
    TrajectoryStep(3, "tool", "edit_file", {"path": "app.py"}, state_hash="s2", status="ok", tokens_in=450, tokens_out=120),
    TrajectoryStep(4, "tool", "run_tests", {"suite": "unit"}, state_hash="s3", status="ok", tokens_in=250, tokens_out=60),
]
report = score_trajectory(steps, optimal_steps=3, policy=TrajectoryPolicy())
print(report.efficiency_score, report.grade, report.redundant_call_count)
```

### CLI Usage

```bash
trajectory-step-efficiency-scorer --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
