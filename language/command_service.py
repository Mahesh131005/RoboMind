"""High-level Natural Language Understanding service orchestrating parsing, validation, and resolution."""

from __future__ import annotations

import logging
from pathlib import Path

from language.command_parser import BaseCommandParser, RuleBasedCommandParser
from language.command_validator import CommandValidator
from language.entity_resolver import EntityResolver
from language.normalizer import InstructionNormalizer, LanguageConfig
from language.schemas import ParseResult, ParseStatus
from perception.scene_understanding import SceneObservation

logger = logging.getLogger("robomind.language.command_service")


class CommandService:
    """Unified interface for converting natural-language text into validated CommandIntent."""

    def __init__(
        self,
        parser: BaseCommandParser | None = None,
        validator: CommandValidator | None = None,
        resolver: EntityResolver | None = None,
        config_path: Path | str | None = None,
    ) -> None:
        if parser is not None:
            self.parser: BaseCommandParser = parser
        else:
            cfg = LanguageConfig.from_json(config_path=config_path)
            normalizer = InstructionNormalizer(cfg)
            self.parser = RuleBasedCommandParser(config=cfg, normalizer=normalizer)

        self.validator: CommandValidator = validator or CommandValidator()
        self.resolver: EntityResolver = resolver or EntityResolver()

    def process_instruction(
        self,
        instruction: str,
        scene_observation: SceneObservation | None = None,
    ) -> ParseResult:
        """Normalize, parse, validate, and optionally resolve an instruction."""
        parsed = self.parser.parse(instruction)
        if parsed.status != ParseStatus.SUCCESS or parsed.intent is None:
            return parsed

        validated = self.validator.validate(parsed.intent)
        if validated.status != ParseStatus.SUCCESS or validated.intent is None:
            return validated

        if scene_observation is not None:
            return self.resolver.resolve(validated.intent, scene_observation)

        return validated
