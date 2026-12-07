"""Deterministic text normalization for natural-language robotic instructions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from configs import PathConfig
from language.schemas import ReferenceFrame


@dataclass(frozen=True)
class LanguageConfig:
    """Loaded NLU configuration from ``configs/language_config.json``."""

    schema_version: str
    default_reference_frame: ReferenceFrame
    robot_frame_keywords: tuple[str, ...]
    world_frame_keywords: tuple[str, ...]
    camera_frame_keywords: tuple[str, ...]
    supported_categories: tuple[str, ...]
    supported_colors: tuple[str, ...]
    filler_prefixes: tuple[str, ...]
    filler_words: tuple[str, ...]
    action_synonyms: dict[str, str]
    object_synonyms: dict[str, str]
    spatial_synonyms: dict[str, str]
    deictic_tokens: tuple[str, ...]

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> LanguageConfig:
        """Load NLU rules and reference-frame policy from JSON."""
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "language_config.json"
        )
        if not target.is_file():
            raise FileNotFoundError(f"Language config file not found: {target}")

        payload: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
        rf = payload.get("reference_frame_policy", {})
        return cls(
            schema_version=str(payload.get("schema_version", "1.0.0")),
            default_reference_frame=ReferenceFrame(
                rf.get("default_frame", ReferenceFrame.OVERVIEW_CAMERA.value)
            ),
            robot_frame_keywords=tuple(rf.get("robot_frame_keywords", ())),
            world_frame_keywords=tuple(rf.get("world_frame_keywords", ())),
            camera_frame_keywords=tuple(rf.get("camera_frame_keywords", ())),
            supported_categories=tuple(payload.get("supported_categories", ())),
            supported_colors=tuple(payload.get("supported_colors", ())),
            filler_prefixes=tuple(payload.get("filler_prefixes", ())),
            filler_words=tuple(payload.get("filler_words", ())),
            action_synonyms=dict(payload.get("action_synonyms", {})),
            object_synonyms=dict(payload.get("object_synonyms", {})),
            spatial_synonyms=dict(payload.get("spatial_synonyms", {})),
            deictic_tokens=tuple(payload.get("deictic_tokens", ())),
        )


@dataclass(frozen=True)
class NormalizationResult:
    """Output of normalizing a user instruction while preserving original text."""

    original_instruction: str
    normalized_instruction: str
    reference_frame_override: ReferenceFrame | None = None
    removed_fillers: list[str] = field(default_factory=list)
    applied_replacements: list[tuple[str, str]] = field(default_factory=list)


def _replace_whole_phrase(text: str, phrase: str, replacement: str) -> tuple[str, bool]:
    pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
    updated, count = pattern.subn(replacement, text)
    return updated, count > 0


class InstructionNormalizer:
    """Normalizes casing, whitespace, punctuation, filler words, and synonyms."""

    def __init__(self, config: LanguageConfig | None = None) -> None:
        self.config: LanguageConfig = config or LanguageConfig.from_json()

    def _extract_reference_frame(self, text: str) -> tuple[str, ReferenceFrame | None]:
        frame_groups = (
            (ReferenceFrame.ROBOT_BASE, self.config.robot_frame_keywords),
            (ReferenceFrame.WORLD, self.config.world_frame_keywords),
            (ReferenceFrame.OVERVIEW_CAMERA, self.config.camera_frame_keywords),
        )
        for frame, phrases in frame_groups:
            for phrase in sorted(phrases, key=len, reverse=True):
                updated, matched = _replace_whole_phrase(text, phrase, " ")
                if matched:
                    return re.sub(r"\s+", " ", updated).strip(), frame
        return text, None

    def normalize(self, instruction: str) -> NormalizationResult:
        """Normalize ``instruction`` deterministically without mutating original intent."""
        original = instruction
        text = instruction.strip().lower()
        # Collapse whitespace and strip decorative punctuation while keeping word separators.
        text = re.sub(r"[,;!?\.]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        removed_fillers: list[str] = []
        replacements: list[tuple[str, str]] = []

        # Extract explicit reference frame qualifiers first.
        text, frame_override = self._extract_reference_frame(text)

        # Strip polite leading prefixes (longest first).
        for prefix in sorted(self.config.filler_prefixes, key=len, reverse=True):
            prefix_re = re.compile(rf"^{re.escape(prefix)}\b\s*")
            if prefix_re.match(text):
                text = prefix_re.sub("", text).strip()
                removed_fillers.append(prefix)

        # Strip standalone filler words and articles ("the", "a", "an").
        for filler in (*self.config.filler_words, "the", "a", "an"):
            updated, matched = _replace_whole_phrase(text, filler, " ")
            if matched:
                text = re.sub(r"\s+", " ", updated).strip()
                removed_fillers.append(filler)

        # Apply spatial phrase synonyms (longest match first to preserve multi-word phrases).
        for src, dst in sorted(
            self.config.spatial_synonyms.items(), key=lambda kv: len(kv[0]), reverse=True
        ):
            updated, matched = _replace_whole_phrase(text, src, dst)
            if matched:
                text = updated
                replacements.append((src, dst))

        # Apply object synonyms.
        for src, dst in sorted(
            self.config.object_synonyms.items(), key=lambda kv: len(kv[0]), reverse=True
        ):
            updated, matched = _replace_whole_phrase(text, src, dst)
            if matched:
                text = updated
                replacements.append((src, dst))

        # Apply action synonyms.
        for src, dst in sorted(
            self.config.action_synonyms.items(), key=lambda kv: len(kv[0]), reverse=True
        ):
            updated, matched = _replace_whole_phrase(text, src, dst)
            if matched:
                text = updated
                replacements.append((src, dst))

        # Contextually normalize "put" -> "move" (directional) or "place" (relational target).
        if re.match(r"^put\b", text):
            if re.search(r"\b(in|on|next to|left of|right of|front of|behind)\b", text):
                text = re.sub(r"^put\b", "place", text, count=1)
                replacements.append(("put", "place"))
            else:
                text = re.sub(r"^put\b", "move", text, count=1)
                replacements.append(("put", "move"))

        text = re.sub(r"\s+", " ", text).strip()
        return NormalizationResult(
            original_instruction=original,
            normalized_instruction=text,
            reference_frame_override=frame_override,
            removed_fillers=removed_fillers,
            applied_replacements=replacements,
        )
