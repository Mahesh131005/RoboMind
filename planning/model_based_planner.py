"""Stage 7 model-based planner combining candidate generation, world-model rollout, and risk scoring."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mujoco

from configs import PathConfig
from language import CommandService, ParseResult, ParseStatus
from perception.scene_understanding import SceneObservation
from planning.candidate_generator import CandidateGenerationConfig, CandidateGenerator, CandidatePlan
from planning.geometry import PlanningConfig
from planning.planning_service import RobotPlanningState
from planning.risk_evaluator import RiskAwareScorer, RiskScoringConfig, ScoredCandidate
from planning.schemas import ActionPlan, PlanningStatus
from simulation import load_stage1_config

if TYPE_CHECKING:
    from robotics.robot_state import RobotState
from world_model.candidate_evaluator import CandidateEvaluation, CandidateWorldModelEvaluator
from world_model.prediction_policy import (
    BaselineAwarePredictionPolicy,
    PredictionPolicyConfig,
    verify_world_model_checkpoints,
)
from world_model.predictor import WorldModelPredictor
from world_model.schemas import WorldState
from world_model.state_encoder import RuntimeObservationEncoder


@dataclass(frozen=True)
class ModelBasedPlanResult:
    """Structured Stage 7 decision output containing ranked candidates and the selected plan."""

    status: PlanningStatus
    original_instruction: str
    selected_candidate: ScoredCandidate | None
    selected_plan: ActionPlan | None
    ranked_candidates: list[ScoredCandidate] = field(default_factory=list)
    evaluations: list[CandidateEvaluation] = field(default_factory=list)
    initial_world_state: WorldState | None = None
    planning_time_ms: float = 0.0
    reason: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "original_instruction": self.original_instruction,
            "planning_time_ms": round(self.planning_time_ms, 3),
            "selected_candidate_id": self.selected_candidate.candidate.candidate_id if self.selected_candidate else None,
            "selected_plan_id": self.selected_plan.plan_id if self.selected_plan else None,
            "num_candidates_generated": len(self.ranked_candidates),
            "ranked_candidates": [sc.to_dict() for sc in self.ranked_candidates],
            "evaluations": [ev.to_dict() for ev in self.evaluations],
            "reason": self.reason,
            "warnings": list(self.warnings),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class ModelBasedPlanner:
    """Orchestrates Stage 3 NLU -> Stage 4 Candidates -> Stage 6 Rollouts -> Stage 7 Risk Ranking."""

    def __init__(
        self,
        robot_model: mujoco.MjModel | None = None,
        predictor: WorldModelPredictor | None = None,
        stage7_config_path: Path | str | None = None,
        planning_config_path: Path | str | None = None,
        language_config_path: Path | str | None = None,
    ) -> None:
        s7_cfg_path = (
            Path(stage7_config_path)
            if stage7_config_path is not None
            else PathConfig().configs_dir / "stage7_config.json"
        )
        raw_s7 = json.loads(s7_cfg_path.read_text(encoding="utf-8")) if s7_cfg_path.is_file() else {}
        ckpt_sec = raw_s7.get("checkpoint", {})

        if robot_model is None:
            sim_cfg = load_stage1_config(root_dir=PathConfig().root_dir)
            scene_xml = sim_cfg.paths.resolve_asset(sim_cfg.simulation.scene_model)
            robot_model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.robot_model = robot_model

        if predictor is None:
            ckpt_dir = PathConfig().root_dir / str(ckpt_sec.get("checkpoint_dir", "artifacts/stage6/checkpoints"))
            verify_world_model_checkpoints(
                checkpoint_dir=ckpt_dir,
                expected_schema_version=str(ckpt_sec.get("expected_schema_version", "1.0.0")),
                expected_num_members=int(ckpt_sec.get("expected_num_members", 3)),
            )
            self.predictor = WorldModelPredictor.from_checkpoint_dir(
                checkpoint_dir=ckpt_dir,
                device=str(ckpt_sec.get("device", "auto")),
                robot_model=robot_model,
            )
        else:
            self.predictor = predictor

        self.planning_config = PlanningConfig.from_json(planning_config_path)
        self.command_service = CommandService(
            config_path=language_config_path or PathConfig().configs_dir / "language_config.json"
        )
        self.candidate_generator = CandidateGenerator(
            planning_config=self.planning_config,
            config=CandidateGenerationConfig.from_json(s7_cfg_path),
        )
        self.policy = BaselineAwarePredictionPolicy(PredictionPolicyConfig.from_json(s7_cfg_path))
        self.candidate_evaluator = CandidateWorldModelEvaluator(
            predictor=self.predictor,
            robot_model=robot_model,
            policy=self.policy,
            planning_config=self.planning_config,
            stage7_config_path=s7_cfg_path,
        )
        self.scorer = RiskAwareScorer(RiskScoringConfig.from_json(s7_cfg_path))
        self.runtime_encoder = RuntimeObservationEncoder()

    def create_plan(
        self,
        command: str | ParseResult,
        scene_observation: SceneObservation,
        robot_state: RobotState,
        planning_robot_state: RobotPlanningState | None = None,
        consecutive_high_residuals: int = 0,
    ) -> ModelBasedPlanResult:
        """Produce ranked candidate plans and select the best feasible risk-aware ActionPlan."""
        t0 = time.perf_counter()

        if isinstance(command, ParseResult):
            parse_res = command
            orig_instr = parse_res.intent.original_instruction if parse_res.intent else ""
        else:
            orig_instr = str(command)
            parse_res = self.command_service.process_instruction(orig_instr, scene_observation=scene_observation)

        if parse_res.status != ParseStatus.SUCCESS or parse_res.intent is None:
            status = PlanningStatus.AMBIGUOUS if parse_res.status == ParseStatus.AMBIGUOUS else PlanningStatus.INVALID
            return ModelBasedPlanResult(
                status=status,
                original_instruction=orig_instr,
                selected_candidate=None,
                selected_plan=None,
                planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                reason=parse_res.clarification_message or parse_res.error_message or "Instruction parsing failed.",
                warnings=list(parse_res.warnings),
            )

        p_rstate = planning_robot_state or RobotPlanningState(
            end_effector_position=tuple(float(v) for v in robot_state.end_effector_position),  # type: ignore[arg-type]
        )
        candidates: list[CandidatePlan] = self.candidate_generator.generate_candidates(
            parse_result=parse_res,
            scene_observation=scene_observation,
            robot_state=p_rstate,
        )
        if not candidates:
            return ModelBasedPlanResult(
                status=PlanningStatus.INFEASIBLE,
                original_instruction=orig_instr,
                selected_candidate=None,
                selected_plan=None,
                planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                reason="No Stage 4 geometrically feasible candidates could be generated.",
            )

        ws, evals = self.candidate_evaluator.evaluate_all(
            candidates=candidates,
            scene_observation=scene_observation,
            robot_state=robot_state,
            encoder=self.runtime_encoder,
            consecutive_high_residuals=consecutive_high_residuals,
        )
        ranked = self.scorer.score_and_rank(candidates, evals)
        feasible_ranked = [sc for sc in ranked if not sc.rejected]

        if not feasible_ranked:
            return ModelBasedPlanResult(
                status=PlanningStatus.INFEASIBLE,
                original_instruction=orig_instr,
                selected_candidate=None,
                selected_plan=None,
                ranked_candidates=ranked,
                evaluations=evals,
                initial_world_state=ws,
                planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                reason="All geometrically generated candidates were rejected by risk/collision constraints.",
            )

        best = feasible_ranked[0]
        return ModelBasedPlanResult(
            status=PlanningStatus.SUCCESS,
            original_instruction=orig_instr,
            selected_candidate=best,
            selected_plan=best.candidate.action_plan,
            ranked_candidates=ranked,
            evaluations=evals,
            initial_world_state=ws,
            planning_time_ms=(time.perf_counter() - t0) * 1000.0,
            reason=f"Selected {best.candidate.candidate_id} ({best.explanation}).",
        )


def create_model_based_plan(
    command: str | ParseResult,
    scene_observation: SceneObservation,
    robot_state: RobotState,
    planner: ModelBasedPlanner | None = None,
    planning_robot_state: RobotPlanningState | None = None,
) -> ModelBasedPlanResult:
    """Convenience entrypoint matching the Stage 7 planning contract."""
    active = planner or ModelBasedPlanner()
    return active.create_plan(
        command=command,
        scene_observation=scene_observation,
        robot_state=robot_state,
        planning_robot_state=planning_robot_state,
    )
