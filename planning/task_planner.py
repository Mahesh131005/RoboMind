"""Task planner generating ordered robotic manipulation action sequences."""

from __future__ import annotations

from language.schemas import ActionType
from planning.geometry import PlanningConfig
from planning.placement_planner import PlannedPlacement
from planning.schemas import (
    ManipulationTask,
    OrientationHint,
    PlannedAction,
    PlanningStatus,
    Pose3D,
    PrimitiveAction,
)


class TaskPlanner:
    """Converts validated placements into ordered ManipulationTask and PlannedAction sequences."""

    def __init__(self, config: PlanningConfig) -> None:
        self.config = config

    def build_tasks(
        self,
        action: ActionType,
        placements: list[PlannedPlacement],
    ) -> tuple[list[ManipulationTask], list[PlannedAction]]:
        """Generate sequential tasks and globally unique ordered PlannedAction steps."""
        tasks: list[ManipulationTask] = []
        all_actions: list[PlannedAction] = []
        step_counter = 0

        def next_step_id() -> str:
            nonlocal step_counter
            step_counter += 1
            return f"step_{step_counter:03d}"

        orient = OrientationHint(self.config.robot.orientation_hint)
        approach_dz = self.config.robot.approach_offset_z_m
        lift_dz = self.config.robot.lift_offset_z_m
        retreat_dz = self.config.robot.retreat_offset_z_m
        place_clear_dz = self.config.robot.place_clearance_z_m

        for idx, pl in enumerate(placements, start=1):
            task_id = f"task_{idx:02d}"
            obj_id = pl.subject_object_id
            px, py, pz = pl.pick_pose.as_tuple()
            frame = pl.pick_pose.reference_frame

            approach_pose = Pose3D(px, py, pz + approach_dz, orient, frame)
            grasp_pose = Pose3D(px, py, pz, orient, frame)
            lift_pose = Pose3D(px, py, pz + lift_dz, orient, frame)

            task_actions: list[PlannedAction] = [
                PlannedAction(
                    step_id=next_step_id(),
                    primitive=PrimitiveAction.APPROACH_OBJECT,
                    object_id=obj_id,
                    target_pose=approach_pose,
                    description=f"Move end-effector above {obj_id} with top-down orientation.",
                    preconditions=["gripper_open", f"{obj_id}_localized"],
                    expected_outcome=f"End-effector hovers {approach_dz:.2f} m above {obj_id}.",
                    safety_constraints=["stay_within_workspace_bounds", "avoid_table_collision"],
                ),
                PlannedAction(
                    step_id=next_step_id(),
                    primitive=PrimitiveAction.DESCEND_TO_GRASP,
                    object_id=obj_id,
                    target_pose=grasp_pose,
                    description=f"Descend vertically to grasp pose for {obj_id}.",
                    preconditions=[f"above_{obj_id}", "gripper_open"],
                    expected_outcome=f"Gripper fingers straddle {obj_id}.",
                    safety_constraints=["vertical_descent_only", "respect_table_clearance"],
                ),
                PlannedAction(
                    step_id=next_step_id(),
                    primitive=PrimitiveAction.CLOSE_GRIPPER,
                    object_id=obj_id,
                    target_pose=None,
                    description=f"Close parallel-jaw gripper to grasp {obj_id}.",
                    preconditions=[f"at_grasp_pose_{obj_id}"],
                    expected_outcome=f"{obj_id} is securely grasped.",
                    safety_constraints=["enforce_gripper_force_limit"],
                ),
                PlannedAction(
                    step_id=next_step_id(),
                    primitive=PrimitiveAction.LIFT_OBJECT,
                    object_id=obj_id,
                    target_pose=lift_pose,
                    description=f"Lift {obj_id} vertically clear of tabletop and neighbors.",
                    preconditions=[f"grasping_{obj_id}"],
                    expected_outcome=f"{obj_id} is held {lift_dz:.2f} m above pick height.",
                    safety_constraints=["maintain_grasp", "vertical_ascent"],
                ),
            ]

            if action == ActionType.MOVE_OBJECT:
                if pl.placement_pose is None:
                    raise ValueError(f"MOVE_OBJECT placement missing for {obj_id}")

                tx, ty, tz = pl.placement_pose.as_tuple()
                t_frame = pl.placement_pose.reference_frame
                transit_z = max(pz + lift_dz, tz + approach_dz)
                transit_pose = Pose3D(tx, ty, transit_z, orient, t_frame)
                place_descend_pose = Pose3D(tx, ty, tz + place_clear_dz, orient, t_frame)
                retreat_pose = Pose3D(tx, ty, tz + retreat_dz, orient, t_frame)
                verify_pose = Pose3D(tx, ty, tz, orient, t_frame)

                task_actions.extend(
                    [
                        PlannedAction(
                            step_id=next_step_id(),
                            primitive=PrimitiveAction.MOVE_TO_TARGET,
                            object_id=obj_id,
                            target_pose=transit_pose,
                            description=f"Transit {obj_id} above target destination.",
                            preconditions=[f"holding_{obj_id}", "lifted_clear"],
                            expected_outcome=f"{obj_id} is positioned above target ({tx:.3f}, {ty:.3f}).",
                            safety_constraints=["maintain_transit_clearance", "avoid_obstacles"],
                        ),
                        PlannedAction(
                            step_id=next_step_id(),
                            primitive=PrimitiveAction.DESCEND_TO_PLACE,
                            object_id=obj_id,
                            target_pose=place_descend_pose,
                            description=f"Lower {obj_id} gently onto target placement pose.",
                            preconditions=[f"above_target_for_{obj_id}", f"holding_{obj_id}"],
                            expected_outcome=f"{obj_id} rests at placement height z={tz:.3f} m.",
                            safety_constraints=["controlled_descent", "avoid_impact"],
                        ),
                        PlannedAction(
                            step_id=next_step_id(),
                            primitive=PrimitiveAction.OPEN_GRIPPER,
                            object_id=obj_id,
                            target_pose=None,
                            description=f"Open gripper to release {obj_id}.",
                            preconditions=[f"at_place_pose_{obj_id}"],
                            expected_outcome=f"{obj_id} is released cleanly.",
                            safety_constraints=["zero_lateral_motion_during_release"],
                        ),
                        PlannedAction(
                            step_id=next_step_id(),
                            primitive=PrimitiveAction.RETREAT,
                            object_id=obj_id,
                            target_pose=retreat_pose,
                            description=f"Retract end-effector vertically above {obj_id}.",
                            preconditions=["gripper_open", f"released_{obj_id}"],
                            expected_outcome="End-effector is clear of placed object and container walls.",
                            safety_constraints=["vertical_retreat_first"],
                        ),
                        PlannedAction(
                            step_id=next_step_id(),
                            primitive=PrimitiveAction.VERIFY_PLACEMENT,
                            object_id=obj_id,
                            target_pose=verify_pose,
                            description=f"Verify {obj_id} settled at expected target pose.",
                            preconditions=[f"retreated_from_{obj_id}"],
                            expected_outcome=f"{obj_id} confirmed near ({tx:.3f}, {ty:.3f}, {tz:.3f}).",
                            safety_constraints=["observation_only_check"],
                        ),
                    ]
                )

            tasks.append(
                ManipulationTask(
                    task_id=task_id,
                    subject_object_id=obj_id,
                    destination_object_id=pl.destination_object_id,
                    spatial_relation=pl.spatial_relation,
                    pick_pose=pl.pick_pose,
                    placement_pose=pl.placement_pose,
                    ordered_actions=task_actions,
                    status=PlanningStatus.SUCCESS,
                    warnings=list(pl.warnings),
                )
            )
            all_actions.extend(task_actions)

        return tasks, all_actions
