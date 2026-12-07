"""Robotic kinematics, IK, trajectory, gripper, grasp, manipulation, and execution package."""

from robotics.closed_loop_executor import ClosedLoopExecutionResult, ClosedLoopExecutor, PhaseExecutionTrace
from robotics.execution_service import ExecutionResult, MotionExecutionService
from robotics.grasp_planner import (
    ContainerReleaseEnvelope,
    GraspConfig,
    GraspPlan,
    GraspPlanner,
    GraspPlanningError,
)
from robotics.gripper_controller import (
    GripperCommandResult,
    GripperConfig,
    GripperController,
    GripperState,
)
from robotics.ik_solver import (
    DampedLeastSquaresIKSolver,
    IKConfig,
    IKResult,
    compute_orientation_error_vector,
)
from robotics.manipulation_service import (
    ManipulationConfig,
    ManipulationResult,
    ManipulationService,
)
from robotics.plan_executor import PlanExecutionResult, PlanExecutor
from robotics.recovery_manager import RecoveryAction, RecoveryManager, RecoveryResult, RecoveryScenario
from robotics.robot_controller import ControllerResult, RobotController
from robotics.robot_state import (
    ARM_ACTUATOR_NAMES,
    ARM_JOINT_NAMES,
    DEFAULT_BASE_BODY,
    DEFAULT_EE_BODY,
    FINGER_JOINT_NAMES,
    GRIPPER_ACTUATOR_NAME,
    RobotKinematicsInfo,
    RobotState,
    RobotStateError,
    forward_kinematics,
    get_end_effector_pose,
    inspect_robot_kinematics,
    read_robot_state,
)
from robotics.safety_monitor import (
    ROBOT_BASE_BODY,
    ROBOT_FINGER_BODIES,
    ROBOT_MOVING_BODIES,
    ContactEvent,
    SafetyCheckResult,
    SafetyMonitor,
    TaskContactPolicy,
)
from robotics.trajectory import (
    JointTrajectory,
    TrajectoryConfig,
    TrajectoryGenerationError,
    generate_cartesian_trajectory,
    generate_joint_trajectory,
    validate_trajectory,
)

__all__ = [
    "ARM_ACTUATOR_NAMES",
    "ARM_JOINT_NAMES",
    "ClosedLoopExecutionResult",
    "ClosedLoopExecutor",
    "ContactEvent",
    "ContainerReleaseEnvelope",
    "ControllerResult",
    "DecisionExecutionReport",
    "DecisionExecutionService",
    "DEFAULT_BASE_BODY",
    "DEFAULT_EE_BODY",
    "DampedLeastSquaresIKSolver",
    "ExecutionResult",
    "FINGER_JOINT_NAMES",
    "GRIPPER_ACTUATOR_NAME",
    "GraspConfig",
    "GraspPlan",
    "GraspPlanner",
    "GraspPlanningError",
    "GripperCommandResult",
    "GripperConfig",
    "GripperController",
    "GripperState",
    "IKConfig",
    "IKResult",
    "JointTrajectory",
    "ManipulationConfig",
    "ManipulationResult",
    "ManipulationService",
    "MotionExecutionService",
    "PlanExecutionResult",
    "PlanExecutor",
    "PhaseExecutionTrace",
    "ROBOT_BASE_BODY",
    "ROBOT_FINGER_BODIES",
    "ROBOT_MOVING_BODIES",
    "RecoveryAction",
    "RecoveryManager",
    "RecoveryResult",
    "RecoveryScenario",
    "RobotController",
    "RobotKinematicsInfo",
    "RobotState",
    "RobotStateError",
    "SafetyCheckResult",
    "SafetyMonitor",
    "TaskContactPolicy",
    "TrajectoryConfig",
    "TrajectoryGenerationError",
    "compute_orientation_error_vector",
    "forward_kinematics",
    "generate_cartesian_trajectory",
    "generate_joint_trajectory",
    "get_end_effector_pose",
    "inspect_robot_kinematics",
    "read_robot_state",
    "validate_trajectory",
]


def __getattr__(name: str):
    if name in {"DecisionExecutionReport", "DecisionExecutionService"}:
        from robotics import decision_execution_service

        return getattr(decision_execution_service, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
