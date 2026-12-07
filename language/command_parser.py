"""Extensible command parser mapping normalized instructions to CommandIntent."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod

from language.normalizer import InstructionNormalizer, LanguageConfig, NormalizationResult
from language.schemas import (
    SCHEMA_VERSION,
    ActionType,
    CommandIntent,
    DestinationSpec,
    DestinationType,
    ObjectCategory,
    ObjectColor,
    ObjectSelector,
    ParseResult,
    ParseStatus,
    Quantifier,
    ReferenceFrame,
    RelativeDirection,
    SelectionStrategy,
    SpatialRelation,
)

logger = logging.getLogger("robomind.language.command_parser")

_CATEGORY_TOKENS: dict[str, tuple[ObjectCategory, bool]] = {
    "cube": (ObjectCategory.CUBE, False),
    "cubes": (ObjectCategory.CUBE, True),
    "container": (ObjectCategory.CONTAINER, False),
    "containers": (ObjectCategory.CONTAINER, True),
    "object": (ObjectCategory.OBJECT, False),
    "objects": (ObjectCategory.OBJECT, True),
}

_COLOR_TOKENS: dict[str, ObjectColor] = {c.value: c for c in ObjectColor}

_UNSUPPORTED_COLORS: tuple[str, ...] = (
    "orange",
    "pink",
    "black",
    "white",
    "gray",
    "grey",
    "brown",
    "cyan",
    "magenta",
)

_RELATION_PATTERNS: tuple[tuple[str, SpatialRelation], ...] = (
    (r"(?:to\s+)?left\s+of", SpatialRelation.LEFT_OF),
    (r"(?:to\s+)?right\s+of", SpatialRelation.RIGHT_OF),
    (r"(?:in\s+)?front\s+of", SpatialRelation.FRONT_OF),
    (r"behind", SpatialRelation.BEHIND),
    (r"next\s+to", SpatialRelation.NEXT_TO),
    (r"in", SpatialRelation.INSIDE),
    (r"on", SpatialRelation.ON),
)

_DIRECTION_PATTERNS: tuple[tuple[str, RelativeDirection], ...] = (
    (r"^(?:to\s+)?left$", RelativeDirection.LEFT),
    (r"^(?:to\s+)?right$", RelativeDirection.RIGHT),
    (r"^(?:to\s+)?front$|^forward$|^in\s+front$", RelativeDirection.FRONT),
    (r"^(?:to\s+)?back$|^backward$|^behind$", RelativeDirection.BEHIND),
    (r"^up$|^upward$", RelativeDirection.UP),
    (r"^down$|^downward$", RelativeDirection.DOWN),
)


class BaseCommandParser(ABC):
    """Abstract parser interface so rule-based or LLM/VLM parsers share one contract."""

    @abstractmethod
    def parse(self, instruction: str) -> ParseResult:
        """Parse a natural-language instruction into a structured ``ParseResult``."""


def _parse_object_selector(phrase: str) -> tuple[ObjectSelector | None, ParseStatus, str | None]:
    cleaned = phrase.strip()
    if not cleaned:
        return None, ParseStatus.INVALID, "Expected an object description, but got nothing."

    tokens = cleaned.split()
    if all(tok in {"it", "this", "that", "there", "here", "them", "one"} for tok in tokens):
        return (
            None,
            ParseStatus.UNSUPPORTED,
            "Standalone pronouns or deictic references ('it', 'that', 'there') are not supported.",
        )

    quantifier = Quantifier.ONE
    strategy = SelectionStrategy.EXACT
    color: ObjectColor | None = None
    category: ObjectCategory | None = None

    for tok in tokens:
        if tok == "all" or tok == "every":
            quantifier = Quantifier.ALL
        elif tok in {"nearest", "closest"}:
            strategy = SelectionStrategy.NEAREST
        elif tok in {"farthest", "furthest"}:
            strategy = SelectionStrategy.FARTHEST
        elif tok in _COLOR_TOKENS:
            if color is not None and color != _COLOR_TOKENS[tok]:
                return (
                    None,
                    ParseStatus.INVALID,
                    f"Conflicting colors specified in object description: {cleaned!r}.",
                )
            color = _COLOR_TOKENS[tok]
        elif tok in _UNSUPPORTED_COLORS:
            return (
                None,
                ParseStatus.UNSUPPORTED,
                f"Color {tok!r} is not supported (supported colors: red, blue, green, yellow, purple).",
            )
        elif tok in _CATEGORY_TOKENS:
            cat, is_plural = _CATEGORY_TOKENS[tok]
            category = cat
            if is_plural:
                quantifier = Quantifier.ALL
        elif tok in {"it", "this", "that", "there", "here", "them"}:
            return (
                None,
                ParseStatus.UNSUPPORTED,
                f"Deictic reference {tok!r} is not supported without prior context.",
            )
        else:
            return (
                None,
                ParseStatus.UNSUPPORTED,
                f"Unrecognized object modifier {tok!r} in {cleaned!r}.",
            )

    if category is None:
        if color is not None:
            category = ObjectCategory.OBJECT
        else:
            return (
                None,
                ParseStatus.INVALID,
                f"Could not identify an object category in {cleaned!r}.",
            )

    selector = ObjectSelector(
        category=category,
        color=color,
        quantifier=quantifier,
        selection_strategy=strategy,
        description=cleaned,
    )
    return selector, ParseStatus.SUCCESS, None


def _parse_destination(
    dest_phrase: str,
    reference_frame: ReferenceFrame,
) -> tuple[DestinationSpec | None, ParseStatus, str | None]:
    cleaned = dest_phrase.strip()
    if not cleaned:
        return None, ParseStatus.INVALID, "Destination phrase is empty."

    if cleaned in {"there", "here", "it", "that"}:
        return (
            None,
            ParseStatus.UNSUPPORTED,
            "Deictic destinations like 'there' or 'here' are not supported yet.",
        )

    # 1. Check directional placement without a reference object (Family D).
    for pattern, rel_dir in _DIRECTION_PATTERNS:
        if re.match(pattern, cleaned):
            return (
                DestinationSpec(
                    destination_type=DestinationType.RELATIVE_POSITION,
                    target_selector=None,
                    spatial_relation=None,
                    relative_direction=rel_dir,
                    reference_frame=reference_frame,
                ),
                ParseStatus.SUCCESS,
                None,
            )

    # 2. Check binary spatial relation + target object (Families B, C, E).
    for rel_pat, relation in _RELATION_PATTERNS:
        match = re.match(rf"^{rel_pat}\s+(.+)$", cleaned)
        if not match:
            continue
        target_phrase = match.group(1).strip()
        target_sel, status, err = _parse_object_selector(target_phrase)
        if status != ParseStatus.SUCCESS or target_sel is None:
            return None, status, err

        dest_type = (
            DestinationType.CONTAINER
            if target_sel.category == ObjectCategory.CONTAINER
            else DestinationType.OBJECT
        )
        return (
            DestinationSpec(
                destination_type=dest_type,
                target_selector=target_sel,
                spatial_relation=relation,
                relative_direction=None,
                reference_frame=reference_frame,
            ),
            ParseStatus.SUCCESS,
            None,
        )

    return (
        None,
        ParseStatus.UNSUPPORTED,
        f"Unsupported or incomplete destination phrase: {cleaned!r}.",
    )


def _split_move_subject_and_destination(body: str) -> tuple[str, str] | None:
    """Split '<subject> <destination>' cleanly on the first spatial/directional boundary."""
    boundary_patterns = [
        r"\b(?:to\s+)?left\s+of\b",
        r"\b(?:to\s+)?right\s+of\b",
        r"\b(?:in\s+)?front\s+of\b",
        r"\bnext\s+to\b",
        r"\bbehind\b",
        r"\bin\b",
        r"\bon\b",
        r"\b(?:to\s+)?(?:left|right|front|back)\b",
        r"\b(?:forward|backward|up|upward|down|downward)\b",
        r"\b(?:there|here)\b",
    ]
    earliest_idx: int | None = None
    for pat in boundary_patterns:
        m = re.search(pat, body)
        if m is not None and (earliest_idx is None or m.start() < earliest_idx):
            earliest_idx = m.start()

    if earliest_idx is None:
        return None
    subj = body[:earliest_idx].strip()
    dest = body[earliest_idx:].strip()
    return subj, dest


class RuleBasedCommandParser(BaseCommandParser):
    """Deterministic, rule-based NLU parser supporting Stage 3 command families."""

    def __init__(
        self,
        config: LanguageConfig | None = None,
        normalizer: InstructionNormalizer | None = None,
    ) -> None:
        self.config: LanguageConfig = config or LanguageConfig.from_json()
        self.normalizer: InstructionNormalizer = normalizer or InstructionNormalizer(self.config)

    def _error_result(
        self,
        status: ParseStatus,
        message: str,
        clarification: str | None = None,
        warnings: list[str] | None = None,
    ) -> ParseResult:
        return ParseResult(
            status=status,
            intent=None,
            error_message=message,
            clarification_message=clarification,
            warnings=warnings or [],
        )

    def parse(self, instruction: str) -> ParseResult:
        if not isinstance(instruction, str) or not instruction.strip():
            return self._error_result(ParseStatus.INVALID, "Instruction must be a non-empty string.")

        norm: NormalizationResult = self.normalizer.normalize(instruction)
        text = norm.normalized_instruction
        if not text:
            return self._error_result(
                ParseStatus.INVALID,
                "Instruction contains no actionable words after normalization.",
            )

        active_frame = norm.reference_frame_override or self.config.default_reference_frame
        warnings: list[str] = []

        # Family F: Compound instruction ("pick up <subj> and (then) (place|move|put) (it|them|<subj>) <dest>")
        compound_match = re.match(
            r"^pick\s+up\s+(.+?)\s+and\s+(?:then\s+)?(?:place|move|put)\s+(.+)$",
            text,
        )
        if compound_match:
            subj_phrase = compound_match.group(1).strip()
            rest_phrase = compound_match.group(2).strip()
            return self._parse_compound(norm, subj_phrase, rest_phrase, active_frame, warnings)

        # Reject multi-clause instructions with "and" that are not supported compound pick-and-place.
        if re.search(r"\band\b", text):
            return self._error_result(
                ParseStatus.UNSUPPORTED,
                f"Multi-action or compound instruction is not supported: {instruction!r}.",
            )

        # Handle bare action verbs with missing subject (e.g., "Pick up the" -> "pick up").
        if text == "pick up":
            return self._error_result(
                ParseStatus.INVALID,
                f"Missing target object in instruction: {instruction!r}.",
                clarification="Which object should I pick up?",
            )
        if text in {"move", "place", "put"}:
            return self._error_result(
                ParseStatus.INVALID,
                f"Missing subject and destination in instruction: {instruction!r}.",
                clarification="Which object should I move, and where should it go?",
            )

        # Family A: PICK_UP ("pick up <subj>" or "pick <subj> up")
        pickup_match = re.match(r"^pick\s+up\s+(.+)$", text) or re.match(
            r"^pick\s+(.+?)\s+up$", text
        )
        if pickup_match:
            subj_phrase = pickup_match.group(1).strip()
            subj_sel, status, err = _parse_object_selector(subj_phrase)
            if status != ParseStatus.SUCCESS or subj_sel is None:
                return self._error_result(status, err or "Invalid pick-up subject.")

            intent = CommandIntent(
                schema_version=SCHEMA_VERSION,
                original_instruction=norm.original_instruction,
                normalized_instruction=norm.normalized_instruction,
                action=ActionType.PICK_UP,
                subject=subj_sel,
                destination=None,
                relation=None,
                requires_confirmation=False,
                warnings=warnings,
            )
            return ParseResult(status=ParseStatus.SUCCESS, intent=intent, warnings=warnings)

        # Families B, C, D, E: MOVE_OBJECT ("(move|place|put) <subj> [<dest>]")
        move_match = re.match(r"^(?:move|place|put)\s+(.+)$", text)
        if move_match:
            body = move_match.group(1).strip()
            split = _split_move_subject_and_destination(body)
            if split is None:
                # Could be a valid subject with a missing destination (e.g. "Move the red cube.")
                subj_sel, status, err = _parse_object_selector(body)
                if status == ParseStatus.SUCCESS and subj_sel is not None:
                    return self._error_result(
                        ParseStatus.INVALID,
                        f"Missing destination for move instruction: {instruction!r}.",
                        clarification=f"Where should I move the {subj_sel.description}?",
                    )
                return self._error_result(
                    status if status != ParseStatus.SUCCESS else ParseStatus.INVALID,
                    err or f"Incomplete move instruction: {instruction!r}.",
                )

            subj_phrase, dest_phrase = split
            subj_sel, s_status, s_err = _parse_object_selector(subj_phrase)
            if s_status != ParseStatus.SUCCESS or subj_sel is None:
                return self._error_result(s_status, s_err or "Invalid subject in move instruction.")

            dest_spec, d_status, d_err = _parse_destination(dest_phrase, active_frame)
            if d_status != ParseStatus.SUCCESS or dest_spec is None:
                return self._error_result(d_status, d_err or "Invalid destination.")

            intent = CommandIntent(
                schema_version=SCHEMA_VERSION,
                original_instruction=norm.original_instruction,
                normalized_instruction=norm.normalized_instruction,
                action=ActionType.MOVE_OBJECT,
                subject=subj_sel,
                destination=dest_spec,
                relation=dest_spec.spatial_relation,
                requires_confirmation=False,
                warnings=warnings,
            )
            return ParseResult(status=ParseStatus.SUCCESS, intent=intent, warnings=warnings)

        return self._error_result(
            ParseStatus.UNSUPPORTED,
            f"Unsupported command structure: {instruction!r}. Supported actions are pick up and move/place.",
        )

    def _parse_compound(
        self,
        norm: NormalizationResult,
        subj_phrase: str,
        rest_phrase: str,
        active_frame: ReferenceFrame,
        warnings: list[str],
    ) -> ParseResult:
        subj_sel, s_status, s_err = _parse_object_selector(subj_phrase)
        if s_status != ParseStatus.SUCCESS or subj_sel is None:
            return self._error_result(s_status, s_err or "Invalid subject in compound instruction.")

        split = _split_move_subject_and_destination(rest_phrase)
        if split is None:
            return self._error_result(
                ParseStatus.INVALID,
                f"Missing placement destination in compound instruction: {norm.original_instruction!r}.",
                clarification=f"Where should I place the {subj_sel.description}?",
            )

        second_subj_phrase, dest_phrase = split
        if second_subj_phrase not in {"it", "them"}:
            second_sel, sec_status, sec_err = _parse_object_selector(second_subj_phrase)
            if sec_status != ParseStatus.SUCCESS or second_sel is None:
                return self._error_result(sec_status, sec_err or "Invalid second clause subject.")
            if (
                second_sel.category != subj_sel.category
                or second_sel.color != subj_sel.color
                or second_sel.quantifier != subj_sel.quantifier
            ):
                return self._error_result(
                    ParseStatus.INVALID,
                    "Compound instruction references two different subjects "
                    f"({subj_sel.description!r} vs {second_sel.description!r}).",
                )

        dest_spec, d_status, d_err = _parse_destination(dest_phrase, active_frame)
        if d_status != ParseStatus.SUCCESS or dest_spec is None:
            return self._error_result(d_status, d_err or "Invalid destination in compound instruction.")

        intent = CommandIntent(
            schema_version=SCHEMA_VERSION,
            original_instruction=norm.original_instruction,
            normalized_instruction=norm.normalized_instruction,
            action=ActionType.MOVE_OBJECT,
            subject=subj_sel,
            destination=dest_spec,
            relation=dest_spec.spatial_relation,
            requires_confirmation=False,
            warnings=warnings,
        )
        return ParseResult(status=ParseStatus.SUCCESS, intent=intent, warnings=warnings)
