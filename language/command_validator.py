"""Semantic validation for parsed RoboMind AI CommandIntent structures."""

from __future__ import annotations

from dataclasses import replace

from language.schemas import (
    ActionType,
    CommandIntent,
    DestinationType,
    ObjectCategory,
    ParseResult,
    ParseStatus,
    Quantifier,
    SelectionStrategy,
    SpatialRelation,
)


class CommandValidator:
    """Validates structural completeness and semantic consistency of CommandIntent."""

    def validate(self, intent: CommandIntent) -> ParseResult:
        """Validate ``intent`` and return a ``ParseResult``."""
        warnings = list(intent.warnings)

        if intent.subject.category == ObjectCategory.CONTAINER:
            return ParseResult(
                status=ParseStatus.INVALID,
                intent=None,
                error_message="The container is a static workspace target and cannot be picked up or moved.",
                warnings=warnings,
            )

        if intent.action == ActionType.PICK_UP:
            if intent.destination is not None:
                return ParseResult(
                    status=ParseStatus.INVALID,
                    intent=None,
                    error_message="PICK_UP intent cannot include a destination specification.",
                    warnings=warnings,
                )
            if intent.subject.quantifier == Quantifier.ALL:
                return ParseResult(
                    status=ParseStatus.UNSUPPORTED,
                    intent=None,
                    error_message=(
                        "Cannot pick up all objects simultaneously without a target destination "
                        "(try 'Put all cubes inside the container')."
                    ),
                    warnings=warnings,
                )
            return ParseResult(status=ParseStatus.SUCCESS, intent=intent, warnings=warnings)

        if intent.action == ActionType.MOVE_OBJECT:
            dest = intent.destination
            if dest is None:
                return ParseResult(
                    status=ParseStatus.INVALID,
                    intent=None,
                    error_message="MOVE_OBJECT intent requires a destination.",
                    clarification_message=f"Where should I move the {intent.subject.description or 'object'}?",
                    warnings=warnings,
                )

            if dest.destination_type in (DestinationType.OBJECT, DestinationType.CONTAINER):
                if dest.target_selector is None or dest.spatial_relation is None:
                    return ParseResult(
                        status=ParseStatus.INVALID,
                        intent=None,
                        error_message="Object/container destination requires both target_selector and spatial_relation.",
                        warnings=warnings,
                    )

                if dest.target_selector.quantifier == Quantifier.ALL:
                    return ParseResult(
                        status=ParseStatus.INVALID,
                        intent=None,
                        error_message="Destination target cannot use quantifier 'ALL'.",
                        warnings=warnings,
                    )

                if (
                    dest.spatial_relation == SpatialRelation.INSIDE
                    and dest.target_selector.category != ObjectCategory.CONTAINER
                ):
                    return ParseResult(
                        status=ParseStatus.INVALID,
                        intent=None,
                        error_message=(
                            f"Spatial relation 'INSIDE' requires a container target, "
                            f"got {dest.target_selector.category.value!r}."
                        ),
                        warnings=warnings,
                    )

                # Reject self-referential exact object placements (e.g. "Move blue cube next to blue cube").
                subj = intent.subject
                tgt = dest.target_selector
                if (
                    subj.quantifier == Quantifier.ONE
                    and subj.selection_strategy == SelectionStrategy.EXACT
                    and tgt.selection_strategy == SelectionStrategy.EXACT
                    and subj.category == tgt.category
                    and subj.color is not None
                    and subj.color == tgt.color
                ):
                    return ParseResult(
                        status=ParseStatus.INVALID,
                        intent=None,
                        error_message=(
                            f"Self-referential placement is invalid: subject and target both "
                            f"specify {subj.color.value} {subj.category.value}."
                        ),
                        warnings=warnings,
                    )

            elif dest.destination_type == DestinationType.RELATIVE_POSITION:
                if dest.relative_direction is None:
                    return ParseResult(
                        status=ParseStatus.INVALID,
                        intent=None,
                        error_message="RELATIVE_POSITION destination requires relative_direction.",
                        warnings=warnings,
                    )

            updated_intent = intent
            if intent.subject.quantifier == Quantifier.ALL:
                batch_msg = "Batch instruction applies to multiple matching objects."
                if batch_msg not in warnings:
                    warnings.append(batch_msg)
                updated_intent = replace(intent, warnings=warnings)

            return ParseResult(status=ParseStatus.SUCCESS, intent=updated_intent, warnings=warnings)

        return ParseResult(
            status=ParseStatus.UNSUPPORTED,
            intent=None,
            error_message=f"Unsupported action type: {intent.action!r}.",
            warnings=warnings,
        )
