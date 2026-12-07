"""Task and spatial planning package for RoboMind AI (Stage 4)."""

from planning.constraints import FeasibilityChecker
from planning.geometry import (
    BoundingBox2D,
    ContainerGeometryConfig,
    EnvironmentGeometryConfig,
    FrameAxes,
    PlanningConfig,
    RobotPlanningConfig,
    SpatialPlanningConfig,
    direction_to_world_vector,
    euclidean_distance_3d,
    frame_axes_from_camera,
    frame_axes_from_robot_base,
    get_frame_axes,
    is_within_robot_reach_approx,
    is_within_tabletop_workspace,
    normalize_vector,
    planar_distance_2d,
    validate_finite_coords,
    world_frame_axes,
)
from planning.object_selector import SelectionResult, select_objects
from planning.placement_planner import ContainerSlotAllocator, PlannedPlacement, PlacementPlanner
from planning.planning_service import PlanningService, RobotPlanningState, create_plan
from planning.schemas import (
    IK_NOT_VERIFIED_LABEL,
    PLAN_SCHEMA_VERSION,
    ActionPlan,
    FeasibilityResult,
    FeasibilitySeverity,
    ManipulationTask,
    OrientationHint,
    PlannedAction,
    PlanningStatus,
    Pose3D,
    PrimitiveAction,
)
from planning.spatial_reasoning import (
    SpatialTargetResult,
    compute_object_relation_target,
    compute_relative_position_target,
    resolve_spatial_destination,
)
from planning.task_planner import TaskPlanner
from planning.candidate_generator import CandidateGenerationConfig, CandidateGenerator, CandidatePlan
from planning.risk_evaluator import RiskAwareScorer, RiskScoringConfig, ScoredCandidate

__all__ = [
    "ActionPlan",
    "BoundingBox2D",
    "CandidateGenerationConfig",
    "CandidateGenerator",
    "CandidatePlan",
    "ContainerGeometryConfig",
    "ContainerSlotAllocator",
    "EnvironmentGeometryConfig",
    "FeasibilityChecker",
    "FeasibilityResult",
    "FeasibilitySeverity",
    "FrameAxes",
    "IK_NOT_VERIFIED_LABEL",
    "ManipulationTask",
    "ModelBasedPlanResult",
    "ModelBasedPlanner",
    "OrientationHint",
    "PLAN_SCHEMA_VERSION",
    "PlannedAction",
    "PlannedPlacement",
    "PlacementPlanner",
    "PlanningConfig",
    "PlanningService",
    "PlanningStatus",
    "Pose3D",
    "PrimitiveAction",
    "RobotPlanningConfig",
    "RobotPlanningState",
    "RiskAwareScorer",
    "RiskScoringConfig",
    "ScoredCandidate",
    "SelectionResult",
    "SpatialPlanningConfig",
    "SpatialTargetResult",
    "TaskPlanner",
    "compute_object_relation_target",
    "compute_relative_position_target",
    "create_model_based_plan",
    "create_plan",
    "direction_to_world_vector",
    "euclidean_distance_3d",
    "frame_axes_from_camera",
    "frame_axes_from_robot_base",
    "get_frame_axes",
    "is_within_robot_reach_approx",
    "is_within_tabletop_workspace",
    "normalize_vector",
    "planar_distance_2d",
    "resolve_spatial_destination",
    "select_objects",
    "validate_finite_coords",
    "world_frame_axes",
]


def __getattr__(name: str):
    if name in {"ModelBasedPlanResult", "ModelBasedPlanner", "create_model_based_plan"}:
        from planning import model_based_planner

        return getattr(model_based_planner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
