"""Stage 6 action-conditioned, object-centric predictive world model package."""

from world_model.action_encoder import ACTION_DIM, ACTION_FEATURE_NAMES, ActionEncoder, ActionFeatureNormalizer
from world_model.candidate_evaluator import CandidateEvaluation, CandidateWorldModelEvaluator
from world_model.data_collection import DataCollectionConfig, collect_world_model_dataset
from world_model.dataset import (
    PreparedWorldModelDataset,
    TransitionSplit,
    load_prepared_dataset,
    prepare_episode_splits,
    validate_transition_arrays,
)
from world_model.dynamics_model import (
    ActionConditionedDynamicsMLP,
    DynamicsModelConfig,
    masked_dynamics_loss,
    select_torch_device,
)
from world_model.ensemble import EnsemblePredictionBatch, WorldModelEnsemble
from world_model.evaluation import ConstantVelocityBaseline, PersistenceBaseline, evaluate_world_model
from world_model.planning_adapter import CandidateRolloutEvaluation, PlanningWorldModelAdapter
from world_model.prediction_monitor import PredictionMonitor, PredictionMonitorConfig, PredictionResidualRecord
from world_model.prediction_policy import (
    BaselineAwarePredictionPolicy,
    CheckpointVerificationError,
    PredictionMethod,
    PredictionPolicyConfig,
    PredictionPolicyDecision,
    verify_world_model_checkpoints,
)
from world_model.predictor import WorldModelPredictor
from world_model.schemas import (
    CUBE_ORDER,
    WORLD_MODEL_SCHEMA_VERSION,
    PredictedWorldState,
    PredictionResult,
    RobotAction,
    WorldObjectState,
    WorldState,
)
from world_model.state_encoder import (
    STATE_DIM,
    STATE_FEATURE_NAMES,
    OfflineSimulatorStateReader,
    RuntimeObservationEncoder,
    StateEncoderConfig,
    StateFeatureEncoder,
    StateFeatureNormalizer,
)
from world_model.training import TrainingConfig, train_single_member, train_world_model_ensemble
from world_model.visualization import (
    render_stage7_decision_overlay,
    render_world_model_prediction_overlay,
    save_prediction_comparison_image,
    save_stage7_decision_visualization,
)

__all__ = [
    "ACTION_DIM",
    "ACTION_FEATURE_NAMES",
    "ActionConditionedDynamicsMLP",
    "ActionEncoder",
    "ActionFeatureNormalizer",
    "CUBE_ORDER",
    "CandidateEvaluation",
    "CandidateRolloutEvaluation",
    "CandidateWorldModelEvaluator",
    "CheckpointVerificationError",
    "ConstantVelocityBaseline",
    "DataCollectionConfig",
    "DynamicsModelConfig",
    "EnsemblePredictionBatch",
    "OfflineSimulatorStateReader",
    "PersistenceBaseline",
    "PlanningWorldModelAdapter",
    "PredictedWorldState",
    "PredictionMethod",
    "PredictionMonitor",
    "PredictionMonitorConfig",
    "PredictionPolicyConfig",
    "PredictionPolicyDecision",
    "PredictionResidualRecord",
    "PredictionResult",
    "BaselineAwarePredictionPolicy",
    "PreparedWorldModelDataset",
    "RobotAction",
    "RuntimeObservationEncoder",
    "STATE_DIM",
    "STATE_FEATURE_NAMES",
    "StateEncoderConfig",
    "StateFeatureEncoder",
    "StateFeatureNormalizer",
    "TrainingConfig",
    "TransitionSplit",
    "WORLD_MODEL_SCHEMA_VERSION",
    "WorldModelEnsemble",
    "WorldModelPredictor",
    "WorldObjectState",
    "WorldState",
    "collect_world_model_dataset",
    "evaluate_world_model",
    "load_prepared_dataset",
    "masked_dynamics_loss",
    "prepare_episode_splits",
    "render_stage7_decision_overlay",
    "render_world_model_prediction_overlay",
    "save_prediction_comparison_image",
    "save_stage7_decision_visualization",
    "select_torch_device",
    "train_single_member",
    "train_world_model_ensemble",
    "validate_transition_arrays",
    "verify_world_model_checkpoints",
]
