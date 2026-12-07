"""Object selection strategies grounded strictly in Stage 2 SceneObservation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from language.schemas import ObjectCategory, ObjectSelector, Quantifier, SelectionStrategy
from perception.scene_understanding import ObjectDetection, SceneObservation
from planning.geometry import euclidean_distance_3d, validate_finite_coords
from planning.schemas import PlanningStatus


@dataclass(frozen=True)
class SelectionResult:
    """Result of resolving a Stage 3 ObjectSelector against perceived scene objects."""

    status: PlanningStatus
    selected_objects: list[ObjectDetection] = field(default_factory=list)
    error_message: str | None = None
    clarification_message: str | None = None
    warnings: list[str] = field(default_factory=list)


def _filter_candidates(
    selector: ObjectSelector,
    scene_observation: SceneObservation,
    exclude_container: bool,
) -> list[ObjectDetection]:
    candidates: list[ObjectDetection] = []
    for det in scene_observation.objects:
        cat_lower = det.category.lower()
        if exclude_container and cat_lower == "container":
            continue
        if selector.category != ObjectCategory.OBJECT:
            if cat_lower != selector.category.value:
                continue
        if selector.color is not None:
            if det.color.lower() != selector.color.value:
                continue
        candidates.append(det)
    return candidates


def select_objects(
    selector: ObjectSelector,
    scene_observation: SceneObservation,
    end_effector_position: Sequence[float] | np.ndarray,
    exclude_container: bool = True,
) -> SelectionResult:
    """Select object(s) using EXACT, NEAREST, FARTHEST, or ALL strategy.

    Distance for NEAREST, FARTHEST, and deterministic ALL ordering is computed as
    3D Euclidean distance from ``end_effector_position`` to each candidate's
    perception-estimated ``position_world``.
    """
    ee_pos = validate_finite_coords(end_effector_position, "end_effector_position")

    candidates = _filter_candidates(
        selector=selector,
        scene_observation=scene_observation,
        exclude_container=exclude_container,
    )

    if not candidates:
        desc = selector.description or selector.category.value
        return SelectionResult(
            status=PlanningStatus.INVALID,
            error_message=f"No eligible objects found in SceneObservation for selector {desc!r}.",
        )

    # Sort deterministically by 3D distance from end-effector, breaking ties by object_id.
    candidates_sorted = sorted(
        candidates,
        key=lambda obj: (euclidean_distance_3d(ee_pos, obj.position_world), obj.object_id),
    )

    if selector.quantifier == Quantifier.ALL:
        return SelectionResult(
            status=PlanningStatus.SUCCESS,
            selected_objects=candidates_sorted,
        )

    if selector.selection_strategy == SelectionStrategy.NEAREST:
        return SelectionResult(
            status=PlanningStatus.SUCCESS,
            selected_objects=[candidates_sorted[0]],
        )

    if selector.selection_strategy == SelectionStrategy.FARTHEST:
        farthest = max(
            candidates,
            key=lambda obj: (euclidean_distance_3d(ee_pos, obj.position_world), obj.object_id),
        )
        return SelectionResult(
            status=PlanningStatus.SUCCESS,
            selected_objects=[farthest],
        )

    # SelectionStrategy.EXACT
    if selector.resolved_object_ids:
        by_id = {obj.object_id: obj for obj in candidates}
        matched = [by_id[oid] for oid in selector.resolved_object_ids if oid in by_id]
        if len(matched) == 1:
            return SelectionResult(status=PlanningStatus.SUCCESS, selected_objects=matched)
        if len(matched) == 0:
            return SelectionResult(
                status=PlanningStatus.INVALID,
                error_message=(
                    f"Resolved object IDs {selector.resolved_object_ids} are not eligible "
                    f"(exclude_container={exclude_container})."
                ),
            )

    if len(candidates_sorted) > 1:
        ids = ", ".join(obj.object_id for obj in candidates_sorted)
        return SelectionResult(
            status=PlanningStatus.AMBIGUOUS,
            error_message=f"Multiple eligible objects match selector ({ids}).",
            clarification_message=f"Multiple objects match ({ids}). Please specify which one.",
        )

    return SelectionResult(status=PlanningStatus.SUCCESS, selected_objects=candidates_sorted)
