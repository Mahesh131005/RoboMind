"""Typed data models and JSON schemas for Stage 3 Natural Language Understanding."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


SCHEMA_VERSION = "1.0.0"


class ActionType(str, Enum):
    """High-level robotic manipulation action categories."""

    PICK_UP = "PICK_UP"
    MOVE_OBJECT = "MOVE_OBJECT"


class ObjectCategory(str, Enum):
    """Supported semantic object categories."""

    CUBE = "cube"
    CONTAINER = "container"
    OBJECT = "object"


class ObjectColor(str, Enum):
    """Supported object color labels."""

    RED = "red"
    BLUE = "blue"
    GREEN = "green"
    YELLOW = "yellow"
    PURPLE = "purple"


class Quantifier(str, Enum):
    """Quantifier indicating single or batch object selection."""

    ONE = "ONE"
    ALL = "ALL"


class SelectionStrategy(str, Enum):
    """Strategy used to select among matching candidate objects."""

    EXACT = "EXACT"
    NEAREST = "NEAREST"
    FARTHEST = "FARTHEST"


class DestinationType(str, Enum):
    """Destination specification categories for placement/movement."""

    OBJECT = "OBJECT"
    CONTAINER = "CONTAINER"
    RELATIVE_POSITION = "RELATIVE_POSITION"


class SpatialRelation(str, Enum):
    """Supported binary spatial relations between subject and target."""

    NEXT_TO = "NEXT_TO"
    INSIDE = "INSIDE"
    ON = "ON"
    LEFT_OF = "LEFT_OF"
    RIGHT_OF = "RIGHT_OF"
    FRONT_OF = "FRONT_OF"
    BEHIND = "BEHIND"


class RelativeDirection(str, Enum):
    """Supported unary directional displacements."""

    LEFT = "LEFT"
    RIGHT = "RIGHT"
    FRONT = "FRONT"
    BEHIND = "BEHIND"
    UP = "UP"
    DOWN = "DOWN"


class ReferenceFrame(str, Enum):
    """Spatial reference frames for interpreting directional commands."""

    OVERVIEW_CAMERA = "OVERVIEW_CAMERA"
    WORLD = "WORLD"
    ROBOT_BASE = "ROBOT_BASE"


class ParseStatus(str, Enum):
    """Outcome statuses for parsing, validation, and entity resolution."""

    SUCCESS = "SUCCESS"
    AMBIGUOUS = "AMBIGUOUS"
    UNSUPPORTED = "UNSUPPORTED"
    INVALID = "INVALID"
    NOT_FOUND = "NOT_FOUND"


@dataclass
class ObjectSelector:
    """Structured description of a target or subject object in the workspace."""

    category: ObjectCategory
    color: ObjectColor | None = None
    quantifier: Quantifier = Quantifier.ONE
    selection_strategy: SelectionStrategy = SelectionStrategy.EXACT
    description: str = ""
    resolved_object_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category.value,
            "color": self.color.value if self.color is not None else None,
            "quantifier": self.quantifier.value,
            "selection_strategy": self.selection_strategy.value,
            "description": self.description,
            "resolved_object_ids": list(self.resolved_object_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObjectSelector:
        raw_color = data.get("color")
        return cls(
            category=ObjectCategory(data["category"]),
            color=ObjectColor(raw_color) if raw_color is not None else None,
            quantifier=Quantifier(data.get("quantifier", Quantifier.ONE.value)),
            selection_strategy=SelectionStrategy(
                data.get("selection_strategy", SelectionStrategy.EXACT.value)
            ),
            description=str(data.get("description", "")),
            resolved_object_ids=[str(x) for x in data.get("resolved_object_ids", [])],
        )


@dataclass
class DestinationSpec:
    """Structured destination for a MOVE_OBJECT intent."""

    destination_type: DestinationType
    target_selector: ObjectSelector | None = None
    spatial_relation: SpatialRelation | None = None
    relative_direction: RelativeDirection | None = None
    reference_frame: ReferenceFrame = ReferenceFrame.OVERVIEW_CAMERA

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination_type": self.destination_type.value,
            "target_selector": (
                self.target_selector.to_dict() if self.target_selector is not None else None
            ),
            "spatial_relation": (
                self.spatial_relation.value if self.spatial_relation is not None else None
            ),
            "relative_direction": (
                self.relative_direction.value if self.relative_direction is not None else None
            ),
            "reference_frame": self.reference_frame.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DestinationSpec:
        raw_target = data.get("target_selector")
        raw_rel = data.get("spatial_relation")
        raw_dir = data.get("relative_direction")
        return cls(
            destination_type=DestinationType(data["destination_type"]),
            target_selector=ObjectSelector.from_dict(raw_target) if raw_target is not None else None,
            spatial_relation=SpatialRelation(raw_rel) if raw_rel is not None else None,
            relative_direction=RelativeDirection(raw_dir) if raw_dir is not None else None,
            reference_frame=ReferenceFrame(
                data.get("reference_frame", ReferenceFrame.OVERVIEW_CAMERA.value)
            ),
        )


@dataclass
class CommandIntent:
    """Validated structured robotic task representation derived from user text."""

    schema_version: str
    original_instruction: str
    normalized_instruction: str
    action: ActionType
    subject: ObjectSelector
    destination: DestinationSpec | None = None
    relation: SpatialRelation | None = None
    requires_confirmation: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "original_instruction": self.original_instruction,
            "normalized_instruction": self.normalized_instruction,
            "action": self.action.value,
            "subject": self.subject.to_dict(),
            "destination": self.destination.to_dict() if self.destination is not None else None,
            "relation": self.relation.value if self.relation is not None else None,
            "requires_confirmation": self.requires_confirmation,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CommandIntent:
        raw_dest = data.get("destination")
        raw_rel = data.get("relation")
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            original_instruction=str(data["original_instruction"]),
            normalized_instruction=str(data["normalized_instruction"]),
            action=ActionType(data["action"]),
            subject=ObjectSelector.from_dict(data["subject"]),
            destination=DestinationSpec.from_dict(raw_dest) if raw_dest is not None else None,
            relation=SpatialRelation(raw_rel) if raw_rel is not None else None,
            requires_confirmation=bool(data.get("requires_confirmation", False)),
            warnings=[str(w) for w in data.get("warnings", [])],
        )


@dataclass
class ParseResult:
    """Complete NLU pipeline result including status, intent, and diagnostics."""

    status: ParseStatus
    intent: CommandIntent | None = None
    error_message: str | None = None
    clarification_message: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "intent": self.intent.to_dict() if self.intent is not None else None,
            "error_message": self.error_message,
            "clarification_message": self.clarification_message,
            "warnings": list(self.warnings),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize ParseResult to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParseResult:
        raw_intent = data.get("intent")
        return cls(
            status=ParseStatus(data["status"]),
            intent=CommandIntent.from_dict(raw_intent) if raw_intent is not None else None,
            error_message=data.get("error_message"),
            clarification_message=data.get("clarification_message"),
            warnings=[str(w) for w in data.get("warnings", [])],
        )

    @classmethod
    def from_json(cls, payload: str) -> ParseResult:
        """Deserialize ParseResult from a JSON string."""
        return cls.from_dict(json.loads(payload))
