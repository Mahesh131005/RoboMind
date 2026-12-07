"""Stage 7 risk-aware multi-objective candidate scorer with mandatory hard safety filters."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from configs import PathConfig
from planning.candidate_generator import CandidatePlan


@dataclass(frozen=True)
class RiskScoringConfig:
    """Normalized weights and hard rejection thresholds loaded from ``stage7_config.json``."""

    w_goal: float = 0.45
    w_risk: float = 0.25
    w_uncertainty: float = 0.15
    w_motion: float = 0.10
    w_complexity: float = 0.05
    goal_scale_m: float = 0.15
    uncertainty_scale_m: float = 0.005
    motion_scale_m: float = 1.20
    complexity_scale: float = 4.0
    reject_collision_risk_threshold: float = 0.85
    high_uncertainty_reject_threshold_m: float = 0.025

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> RiskScoringConfig:
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "stage7_config.json"
        )
        if not target.is_file():
            return cls()
        payload = json.loads(target.read_text(encoding="utf-8"))
        rs = payload.get("risk_scoring", {})
        w = rs.get("weights", {})
        n = rs.get("normalization", {})
        return cls(
            w_goal=float(w.get("w_goal", 0.45)),
            w_risk=float(w.get("w_risk", 0.25)),
            w_uncertainty=float(w.get("w_uncertainty", 0.15)),
            w_motion=float(w.get("w_motion", 0.10)),
            w_complexity=float(w.get("w_complexity", 0.05)),
            goal_scale_m=float(n.get("goal_scale_m", 0.15)),
            uncertainty_scale_m=float(n.get("uncertainty_scale_m", 0.005)),
            motion_scale_m=float(n.get("motion_scale_m", 1.20)),
            complexity_scale=float(n.get("complexity_scale", 4.0)),
            reject_collision_risk_threshold=float(rs.get("reject_collision_risk_threshold", 0.85)),
            high_uncertainty_reject_threshold_m=float(rs.get("high_uncertainty_reject_threshold_m", 0.025)),
        )


@dataclass(frozen=True)
class ScoredCandidate:
    """Ranked candidate record with normalized cost breakdown and explainability."""

    candidate: CandidatePlan
    evaluation: Any  # CandidateEvaluation (kept typed loosely here to avoid circular import)
    normalized_components: dict[str, float]
    total_cost: float
    rank: int
    rejected: bool
    rejection_reason: str | None = None
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "candidate_id": self.candidate.candidate_id,
            "label": self.candidate.label,
            "strategy": self.candidate.strategy,
            "rejected": self.rejected,
            "rejection_reason": self.rejection_reason,
            "total_cost": None if self.total_cost == float("inf") else round(self.total_cost, 5),
            "normalized_components": {k: round(float(v), 5) for k, v in self.normalized_components.items()},
            "explanation": self.explanation,
        }


class RiskAwareScorer:
    """Ranks candidate plans strictly after hard geometric and safety filters."""

    def __init__(self, config: RiskScoringConfig | None = None) -> None:
        self.config = config or RiskScoringConfig.from_json()

    def score_and_rank(
        self,
        candidates: Sequence[CandidatePlan],
        evaluations: Sequence[Any],
    ) -> list[ScoredCandidate]:
        """Filter invalid/colliding candidates first, normalize terms, and rank deterministically."""
        if len(candidates) != len(evaluations):
            raise ValueError("candidates and evaluations must have equal length")

        cfg = self.config
        provisional: list[tuple[CandidatePlan, Any, dict[str, float], float, bool, str | None, str]] = []

        for cand, ev in zip(candidates, evaluations):
            rejected = False
            reason: str | None = None

            if not cand.is_geometrically_feasible:
                rejected = True
                reason = "Failed mandatory Stage 4 geometric feasibility checks."
            elif ev.feasibility_status in {"INFEASIBLE", "COLLISION_RISK_REJECTED"}:
                rejected = True
                reason = f"Rejected by world-model safety/collision gate ({ev.feasibility_status})."
            elif float(ev.predicted_collision_risk) >= cfg.reject_collision_risk_threshold:
                rejected = True
                reason = (
                    f"Predicted collision risk {ev.predicted_collision_risk:.3f} >= "
                    f"threshold {cfg.reject_collision_risk_threshold:.3f}."
                )
            elif float(ev.uncertainty_score) > cfg.high_uncertainty_reject_threshold_m:
                rejected = True
                reason = (
                    f"Ensemble uncertainty {ev.uncertainty_score:.4f} m exceeds hard limit "
                    f"{cfg.high_uncertainty_reject_threshold_m:.4f} m."
                )

            g_norm = min(2.0, max(0.0, float(ev.predicted_goal_distance) / max(1e-6, cfg.goal_scale_m)))
            r_norm = min(1.0, max(0.0, float(ev.predicted_collision_risk)))
            u_norm = min(2.0, max(0.0, float(ev.uncertainty_score) / max(1e-6, cfg.uncertainty_scale_m)))
            m_norm = min(2.0, max(0.0, float(cand.estimated_motion_distance_m) / max(1e-6, cfg.motion_scale_m)))
            c_norm = min(2.0, max(0.0, float(cand.complexity_score) / max(1e-6, cfg.complexity_scale)))

            comps = {
                "goal_distance": g_norm,
                "collision_risk": r_norm,
                "uncertainty": u_norm,
                "motion_cost": m_norm,
                "complexity": c_norm,
            }

            if rejected:
                cost = float("inf")
                expl = f"REJECTED: {reason}"
            else:
                cost = (
                    cfg.w_goal * g_norm
                    + cfg.w_risk * r_norm
                    + cfg.w_uncertainty * u_norm
                    + cfg.w_motion * m_norm
                    + cfg.w_complexity * c_norm
                )
                expl = (
                    f"cost={cost:.4f} (goal={g_norm:.2f}, risk={r_norm:.2f}, unc={u_norm:.2f}, "
                    f"motion={m_norm:.2f}, method={ev.prediction_method_used})"
                )

            provisional.append((cand, ev, comps, cost, rejected, reason, expl))

        # Deterministic sorting: feasible lowest cost first, tie-broken by motion cost and candidate_id.
        provisional.sort(
            key=lambda item: (
                item[4],  # rejected False < True
                round(item[3], 9),
                round(item[0].estimated_motion_distance_m, 6),
                item[0].candidate_id,
            )
        )

        ranked: list[ScoredCandidate] = []
        for idx, (cand, ev, comps, cost, rej, reason, expl) in enumerate(provisional, start=1):
            ranked.append(
                ScoredCandidate(
                    candidate=cand,
                    evaluation=ev,
                    normalized_components=comps,
                    total_cost=cost,
                    rank=idx,
                    rejected=rej,
                    rejection_reason=reason,
                    explanation=expl,
                )
            )
        return ranked
