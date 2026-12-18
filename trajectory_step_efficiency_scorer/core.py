"""Core trajectory efficiency scoring engine for multi-step agent runs."""
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


class TrajectoryValidationError(ValueError):
    """Raised when trajectory input or policy parameters are invalid."""


@dataclass(frozen=True)
class TrajectoryPolicy:
    """Configuration thresholds and penalty weights for trajectory scoring."""

    max_consecutive_retries: int = 2
    cycle_min_period: int = 2
    cycle_max_period: int = 4
    duplicate_penalty: float = 12.0
    retry_loop_penalty: float = 15.0
    backtrack_penalty: float = 14.0
    cycle_penalty: float = 18.0
    error_step_penalty: float = 4.0
    overhead_weight: float = 30.0

    def __post_init__(self) -> None:
        if self.max_consecutive_retries < 1:
            raise TrajectoryValidationError("max_consecutive_retries must be >= 1")
        if self.cycle_min_period < 2 or self.cycle_max_period < self.cycle_min_period:
            raise TrajectoryValidationError("invalid cycle period bounds")


@dataclass(frozen=True)
class TrajectoryStep:
    """Single step recorded during an autonomous agent execution."""

    step_id: int
    action_type: str
    tool_name: str
    args: Dict[str, Any] = field(default_factory=dict)
    state_hash: str = ""
    status: str = "ok"
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return max(0, self.tokens_in) + max(0, self.tokens_out)


@dataclass(frozen=True)
class EfficiencyFinding:
    """Diagnostic finding describing wasted or looping trajectory behavior."""

    code: str
    severity: str
    step_ids: Tuple[int, ...]
    detail: str
    wasted_tokens: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "step_ids": list(self.step_ids),
            "detail": self.detail,
            "wasted_tokens": self.wasted_tokens,
        }


@dataclass(frozen=True)
class TrajectoryEfficiencyReport:
    """Aggregate efficiency score, waste metrics, and findings for a trajectory."""

    total_steps: int
    effective_steps: int
    optimal_steps: int
    optimal_path_efficiency: float
    token_efficiency_ratio: float
    total_tokens: int
    wasted_tokens: int
    total_latency_ms: float
    redundant_call_count: int
    retry_loop_count: int
    backtrack_count: int
    cycle_count: int
    error_step_count: int
    efficiency_score: float
    grade: str
    findings: Tuple[EfficiencyFinding, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "effective_steps": self.effective_steps,
            "optimal_steps": self.optimal_steps,
            "optimal_path_efficiency": self.optimal_path_efficiency,
            "token_efficiency_ratio": self.token_efficiency_ratio,
            "total_tokens": self.total_tokens,
            "wasted_tokens": self.wasted_tokens,
            "total_latency_ms": self.total_latency_ms,
            "redundant_call_count": self.redundant_call_count,
            "retry_loop_count": self.retry_loop_count,
            "backtrack_count": self.backtrack_count,
            "cycle_count": self.cycle_count,
            "error_step_count": self.error_step_count,
            "efficiency_score": self.efficiency_score,
            "grade": self.grade,
            "findings": [f.to_dict() for f in self.findings],
        }


def canonicalize_args(args: Any) -> str:
    """Serialize tool arguments deterministically regardless of dict key order."""
    return json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def _call_signature(step: TrajectoryStep) -> str:
    payload = f"{step.action_type}:{step.tool_name}:{canonicalize_args(step.args)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def steps_from_dicts(raw_steps: Sequence[Dict[str, Any]]) -> List[TrajectoryStep]:
    """Convert raw dictionary records into validated TrajectoryStep objects."""
    if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)):
        raise TrajectoryValidationError("steps must be a sequence of objects")
    out: List[TrajectoryStep] = []
    for idx, item in enumerate(raw_steps, start=1):
        if not isinstance(item, dict):
            raise TrajectoryValidationError(f"step at index {idx - 1} must be a dict")
        out.append(
            TrajectoryStep(
                step_id=int(item.get("step_id", idx)),
                action_type=str(item.get("action_type", "tool")),
                tool_name=str(item.get("tool_name", "")),
                args=dict(item.get("args") or {}),
                state_hash=str(item.get("state_hash", "")),
                status=str(item.get("status", "ok")).lower(),
                tokens_in=int(item.get("tokens_in", 0)),
                tokens_out=int(item.get("tokens_out", 0)),
                latency_ms=float(item.get("latency_ms", 0.0)),
            )
        )
    return out


def _grade_for_score(score: float) -> str:
    if score >= 90.0:
        return "A"
    if score >= 78.0:
        return "B"
    if score >= 62.0:
        return "C"
    if score >= 45.0:
        return "D"
    return "F"


def score_trajectory(
    steps: Sequence[TrajectoryStep],
    optimal_steps: Optional[int] = None,
    policy: Optional[TrajectoryPolicy] = None,
) -> TrajectoryEfficiencyReport:
    """Analyze a trajectory for duplicates, retry loops, backtracks, and cycle overhead."""
    cfg = policy or TrajectoryPolicy()
    step_list = list(steps)
    total = len(step_list)
    if optimal_steps is not None and optimal_steps < 0:
        raise TrajectoryValidationError("optimal_steps cannot be negative")

    if total == 0:
        opt = 0 if optimal_steps is None else optimal_steps
        return TrajectoryEfficiencyReport(
            total_steps=0,
            effective_steps=0,
            optimal_steps=opt,
            optimal_path_efficiency=1.0 if opt == 0 else 0.0,
            token_efficiency_ratio=1.0,
            total_tokens=0,
            wasted_tokens=0,
            total_latency_ms=0.0,
            redundant_call_count=0,
            retry_loop_count=0,
            backtrack_count=0,
            cycle_count=0,
            error_step_count=0,
            efficiency_score=100.0 if opt == 0 else 0.0,
            grade="A" if opt == 0 else "F",
            findings=(),
        )

    findings: List[EfficiencyFinding] = []
    wasted_step_ids = set()

    # 1. Duplicate calls (exact same action+tool+args occurring without intermediate state progression)
    seen_calls_at_state: Dict[Tuple[str, str], int] = {}
    seen_calls_anytime: Dict[str, List[int]] = {}
    redundant_count = 0
    for idx, step in enumerate(step_list):
        sig = _call_signature(step)
        state_key = step.state_hash or f"__idx_{idx}"
        pair = (sig, state_key)
        if pair in seen_calls_at_state and step.status == "ok":
            prev_id = seen_calls_at_state[pair]
            redundant_count += 1
            wasted_step_ids.add(step.step_id)
            findings.append(
                EfficiencyFinding(
                    code="DUPLICATE_TOOL_CALL",
                    severity="medium",
                    step_ids=(prev_id, step.step_id),
                    detail=f"Repeated identical call to '{step.tool_name}' on unchanged state '{state_key}'",
                    wasted_tokens=step.total_tokens,
                )
            )
        else:
            seen_calls_at_state[pair] = step.step_id
        seen_calls_anytime.setdefault(sig, []).append(step.step_id)

    # 2. Consecutive retry loops on same tool (especially errors/failures)
    retry_loop_count = 0
    run_start = 0
    while run_start < total:
        run_end = run_start + 1
        while (
            run_end < total
            and step_list[run_end].tool_name == step_list[run_start].tool_name
            and step_list[run_end].tool_name != ""
            and (
                step_list[run_end - 1].status != "ok"
                or _call_signature(step_list[run_end]) == _call_signature(step_list[run_start])
            )
        ):
            run_end += 1
        run_len = run_end - run_start
        if run_len > cfg.max_consecutive_retries:
            retry_loop_count += 1
            loop_steps = step_list[run_start:run_end]
            extra_steps = loop_steps[1:]
            for s in extra_steps:
                wasted_step_ids.add(s.step_id)
            findings.append(
                EfficiencyFinding(
                    code="RETRY_LOOP",
                    severity="high",
                    step_ids=tuple(s.step_id for s in loop_steps),
                    detail=f"Tool '{step_list[run_start].tool_name}' retried {run_len} consecutive times",
                    wasted_tokens=sum(s.total_tokens for s in extra_steps),
                )
            )
        run_start = run_end

    # 3. State backtracks (A -> B -> A oscillation)
    backtrack_count = 0
    visited_states: Dict[str, int] = {}
    last_state: Optional[str] = None
    for step in step_list:
        sh = step.state_hash.strip()
        if not sh:
            continue
        if last_state is not None and sh != last_state and sh in visited_states:
            backtrack_count += 1
            wasted_step_ids.add(step.step_id)
            findings.append(
                EfficiencyFinding(
                    code="STATE_BACKTRACK",
                    severity="high",
                    step_ids=(visited_states[sh], step.step_id),
                    detail=f"Trajectory backtracked to prior state '{sh}' from '{last_state}'",
                    wasted_tokens=step.total_tokens,
                )
            )
        visited_states[sh] = step.step_id
        last_state = sh

    # 4. Periodic multi-step action cycles (e.g. A,B,A,B)
    cycle_count = 0
    sigs = [_call_signature(s) for s in step_list]
    covered_cycle_indices = set()
    for period in range(cfg.cycle_min_period, cfg.cycle_max_period + 1):
        i = 0
        while i + 2 * period <= total:
            if i in covered_cycle_indices:
                i += 1
                continue
            block1 = sigs[i : i + period]
            block2 = sigs[i + period : i + 2 * period]
            if block1 == block2 and len(set(block1)) > 1:
                cycle_count += 1
                repeat_steps = step_list[i + period : i + 2 * period]
                for idx_c in range(i + period, i + 2 * period):
                    covered_cycle_indices.add(idx_c)
                    wasted_step_ids.add(step_list[idx_c].step_id)
                findings.append(
                    EfficiencyFinding(
                        code="PERIODIC_CYCLE",
                        severity="high",
                        step_ids=tuple(s.step_id for s in step_list[i : i + 2 * period]),
                        detail=f"Detected repeating {period}-step action cycle",
                        wasted_tokens=sum(s.total_tokens for s in repeat_steps),
                    )
                )
                i += 2 * period
            else:
                i += 1

    error_step_count = sum(1 for s in step_list if s.status != "ok")
    for s in step_list:
        if s.status != "ok":
            wasted_step_ids.add(s.step_id)

    effective_steps = max(0, total - len(wasted_step_ids))
    inferred_optimal = max(1, effective_steps) if total > 0 else 0
    opt = optimal_steps if optimal_steps is not None else inferred_optimal
    if opt == 0:
        path_eff = 1.0 if total == 0 else 0.0
    else:
        path_eff = round(min(1.0, opt / float(total)), 4)

    total_tokens = sum(s.total_tokens for s in step_list)
    wasted_tokens = sum(s.total_tokens for s in step_list if s.step_id in wasted_step_ids)
    token_eff = 1.0 if total_tokens == 0 else round(max(0.0, (total_tokens - wasted_tokens) / float(total_tokens)), 4)
    total_latency = round(sum(max(0.0, s.latency_ms) for s in step_list), 2)

    overhead_penalty = max(0.0, 1.0 - path_eff) * cfg.overhead_weight
    raw_penalty = (
        redundant_count * cfg.duplicate_penalty
        + retry_loop_count * cfg.retry_loop_penalty
        + backtrack_count * cfg.backtrack_penalty
        + cycle_count * cfg.cycle_penalty
        + error_step_count * cfg.error_step_penalty
        + overhead_penalty
    )
    score = round(max(0.0, min(100.0, 100.0 - raw_penalty)), 2)

    return TrajectoryEfficiencyReport(
        total_steps=total,
        effective_steps=effective_steps,
        optimal_steps=opt,
        optimal_path_efficiency=path_eff,
        token_efficiency_ratio=token_eff,
        total_tokens=total_tokens,
        wasted_tokens=wasted_tokens,
        total_latency_ms=total_latency,
        redundant_call_count=redundant_count,
        retry_loop_count=retry_loop_count,
        backtrack_count=backtrack_count,
        cycle_count=cycle_count,
        error_step_count=error_step_count,
        efficiency_score=score,
        grade=_grade_for_score(score),
        findings=tuple(findings),
    )
