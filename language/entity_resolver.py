"""Entity resolution grounding CommandIntent against Stage 2 SceneObservation."""

from __future__ import annotations

from dataclasses import replace

from language.schemas import (
    CommandIntent,
    DestinationSpec,
    ObjectCategory,
    ObjectSelector,
    ParseResult,
    ParseStatus,
    Quantifier,
    SelectionStrategy,
)
from perception.scene_understanding import ObjectDetection, SceneObservation


def _match_candidates(
    selector: ObjectSelector,
    scene_observation: SceneObservation,
) -> list[ObjectDetection]:
    matches: list[ObjectDetection] = []
    for det in scene_observation.objects:
        if selector.category != ObjectCategory.OBJECT:
            if det.category.lower() != selector.category.value:
                continue
        if selector.color is not None:
            if det.color.lower() != selector.color.value:
                continue
        matches.append(det)
    return matches


def _resolve_selector(
    selector: ObjectSelector,
    scene_observation: SceneObservation,
    role_label: str,
) -> tuple[ObjectSelector | None, ParseStatus, str | None, str | None]:
    matches = _match_candidates(selector, scene_observation)

    if len(matches) == 0:
        desc = selector.description or (
            f"{selector.color.value} {selector.category.value}"
            if selector.color is not None
            else selector.category.value
        )
        return (
            None,
            ParseStatus.NOT_FOUND,
            f"Requested {role_label} ({desc}) was not found in the current scene observation.",
            None,
        )

    # Preserve NEAREST/FARTHEST strategies for Stage 4 geometric planning.
    if selector.selection_strategy in (SelectionStrategy.NEAREST, SelectionStrategy.FARTHEST):
        preserved = replace(selector, resolved_object_ids=[])
        return preserved, ParseStatus.SUCCESS, None, None

    if selector.quantifier == Quantifier.ALL:
        resolved = replace(selector, resolved_object_ids=[m.object_id for m in matches])
        return resolved, ParseStatus.SUCCESS, None, None

    if len(matches) > 1:
        ids = ", ".join(m.object_id for m in matches)
        return (
            None,
            ParseStatus.AMBIGUOUS,
            f"Multiple objects match {role_label} ({selector.description or selector.category.value}): {ids}.",
            f"Multiple objects match ({ids}). Please specify a color or use 'nearest', 'farthest', or 'all'.",
        )

    resolved = replace(selector, resolved_object_ids=[matches[0].object_id])
    return resolved, ParseStatus.SUCCESS, None, None


class EntityResolver:
    """Resolves parsed ObjectSelectors strictly against a Stage 2 SceneObservation."""

    def resolve(
        self,
        intent: CommandIntent,
        scene_observation: SceneObservation,
    ) -> ParseResult:
        """Ground ``intent`` against ``scene_observation`` without simulator ground truth."""
        warnings = list(intent.warnings)

        resolved_subj, s_status, s_err, s_clar = _resolve_selector(
            intent.subject, scene_observation, role_label="subject"
        )
        if s_status != ParseStatus.SUCCESS or resolved_subj is None:
            return ParseResult(
                status=s_status,
                intent=None,
                error_message=s_err,
                clarification_message=s_clar,
                warnings=warnings,
            )

        resolved_dest: DestinationSpec | None = intent.destination
        if intent.destination is not None and intent.destination.target_selector is not None:
            resolved_tgt, t_status, t_err, t_clar = _resolve_selector(
                intent.destination.target_selector,
                scene_observation,
                role_label="destination target",
            )
            if t_status != ParseStatus.SUCCESS or resolved_tgt is None:
                return ParseResult(
                    status=t_status,
                    intent=None,
                    error_message=t_err,
                    clarification_message=t_clar,
                    warnings=warnings,
                )

            # Prevent same-object self-referential placement after entity resolution.
            if (
                len(resolved_subj.resolved_object_ids) == 1
                and len(resolved_tgt.resolved_object_ids) == 1
                and resolved_subj.resolved_object_ids[0] == resolved_tgt.resolved_object_ids[0]
            ):
                same_id = resolved_subj.resolved_object_ids[0]
                return ParseResult(
                    status=ParseStatus.INVALID,
                    intent=None,
                    error_message=f"Subject and destination resolve to the same object ({same_id!r}).",
                    warnings=warnings,
                )

            resolved_dest = replace(intent.destination, target_selector=resolved_tgt)

        if resolved_subj.selection_strategy in (
            SelectionStrategy.NEAREST,
            SelectionStrategy.FARTHEST,
        ):
            defer_msg = (
                f"Selection strategy '{resolved_subj.selection_strategy.value}' preserved; "
                "final physical target will be resolved by Stage 4."
            )
            if defer_msg not in warnings:
                warnings.append(defer_msg)

        resolved_intent = replace(
            intent,
            subject=resolved_subj,
            destination=resolved_dest,
            warnings=warnings,
        )
        return ParseResult(status=ParseStatus.SUCCESS, intent=resolved_intent, warnings=warnings)
