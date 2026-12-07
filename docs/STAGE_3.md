# Stage 3 — Natural Language Understanding and Task Representation

## Overview

Stage 3 implements a deterministic, rule-based Natural Language Understanding (NLU) subsystem for **RoboMind AI**. It converts human manipulation instructions into validated, JSON-serializable `CommandIntent` / `ParseResult` objects and resolves object references strictly against Stage 2 `SceneObservation` perception outputs—without reading simulator ground truth or actuating the robot.

> **Architectural Note:** This stage uses a deterministic rule-based parser (`RuleBasedCommandParser`) implementing `BaseCommandParser`. It is **not** a trained VLM or end-to-end Vision-Language-Action (VLA) model. The `BaseCommandParser` interface allows a future local LLM/VLM parser to be plugged into `CommandService` without changing downstream Stage 4 planning interfaces.

## Architecture

```text
User Instruction (str)
        │
        ▼
InstructionNormalizer (language/normalizer.py)
  ├── Lowercasing, whitespace & punctuation cleanup
  ├── Reference-frame qualifier extraction (OVERVIEW_CAMERA / WORLD / ROBOT_BASE)
  ├── Filler prefix/word removal & synonym mapping (configs/language_config.json)
  └── Contextual "put" -> "move" / "place"
        │
        ▼
RuleBasedCommandParser (language/command_parser.py : BaseCommandParser)
  ├── Families A-F (PICK_UP, MOVE_OBJECT, ALL, NEAREST/FARTHEST, relations, compound)
  └── Produces ParseResult(status, CommandIntent)
        │
        ▼
CommandValidator (language/command_validator.py)
  ├── Structural completeness & destination checks
  ├── Self-referential placement & INSIDE-non-container rejection
  └── Static container movement rejection
        │
        ▼
EntityResolver (language/entity_resolver.py)
  ├── Grounds ObjectSelectors strictly against Stage 2 SceneObservation
  ├── Detects NOT_FOUND and AMBIGUOUS multi-match selections
  └── Preserves NEAREST / FARTHEST strategies for Stage 4
        │
        ▼
CommandService (language/command_service.py)
  └── process_instruction(instruction, scene_observation=None) -> ParseResult
```

## Supported Command Families

1. **Family A — `PICK_UP`**: `"Pick up the red cube."`, `"Grab the blue block."`
2. **Family B — `MOVE_OBJECT` (`NEXT_TO`)**: `"Move the blue cube next to the green cube."`
3. **Family C — Batch `ALL` to `CONTAINER`**: `"Put all cubes inside the container."`
4. **Family D — Relative Direction + Strategy (`NEAREST` / `FARTHEST`)**: `"Move the nearest object to the left."`
5. **Family E — Relational Placement**: `LEFT_OF`, `RIGHT_OF`, `FRONT_OF`, `BEHIND`, `ON`, `NEXT_TO`, `INSIDE`
6. **Family F — Compound Pick-and-Place**: `"Pick up the yellow cube and place it inside the container."` -> normalized to a single `MOVE_OBJECT` intent.

## Spatial Reference-Frame Policy

Configured in `configs/language_config.json`:

- **`OVERVIEW_CAMERA`** *(default)*: Used for unqualified user-relative directions (`left`, `right`, `front`, `behind`).
- **`ROBOT_BASE`**: Selected when explicitly requested (e.g., `"in robot base frame"`, `"relative to the robot"`).
- **`WORLD`**: Selected when explicitly requested (e.g., `"in world coordinates"`).

Coordinates are **not** computed in Stage 3; Stage 4 resolves geometric coordinates from the reference frame and scene.

## Ambiguity, Validation & Error Handling

- **`AMBIGUOUS`**: Returned with a `clarification_message` when multiple scene objects match an `EXACT` `ONE` selector (e.g., `"Pick up the cube."` when four cubes are present).
- **`NOT_FOUND`**: Returned when zero matching objects exist in `SceneObservation` (e.g., `"Pick up the purple cube."`).
- **`INVALID`**: Returned for missing destinations (`"Move the red cube."`), self-referential placements (`"Move the blue cube next to the blue cube."`), conflicting compound subjects, or placing inside a non-container.
- **`UNSUPPORTED`**: Returned for standalone deictic pronouns (`"Move it there."`), unsupported colors, or out-of-scope verbs.

## Example Input & JSON Output

Input: `"Pick up the yellow cube and place it inside the container."`

```json
{
  "status": "SUCCESS",
  "intent": {
    "schema_version": "1.0.0",
    "original_instruction": "Pick up the yellow cube and place it inside the container.",
    "normalized_instruction": "pick up yellow cube and place it in container",
    "action": "MOVE_OBJECT",
    "subject": {
      "category": "cube",
      "color": "yellow",
      "quantifier": "ONE",
      "selection_strategy": "EXACT",
      "description": "yellow cube",
      "resolved_object_ids": ["cube_yellow"]
    },
    "destination": {
      "destination_type": "CONTAINER",
      "target_selector": {
        "category": "container",
        "color": null,
        "quantifier": "ONE",
        "selection_strategy": "EXACT",
        "description": "container",
        "resolved_object_ids": ["container"]
      },
      "spatial_relation": "INSIDE",
      "relative_direction": null,
      "reference_frame": "OVERVIEW_CAMERA"
    },
    "relation": "INSIDE",
    "requires_confirmation": false,
    "warnings": []
  },
  "error_message": null,
  "clarification_message": null,
  "warnings": []
}
```

## Known Limitations

- Deterministic grammar covers the supported manipulation families (`PICK_UP`, `MOVE_OBJECT`) and does not support multi-step sequential plans with different subjects.
- Conversational pronoun coreference across separate turns (`"Move it there."`) is not supported yet.
- `NEAREST` / `FARTHEST` resolution defers physical distance selection to Stage 4.
