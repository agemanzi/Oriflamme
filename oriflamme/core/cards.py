"""Card registry, loaded from cards/base.yaml.

`key` is the card NAME; `ability` is separate on purpose: Shapeshifter copies an
ability but keeps its own name (a Shapeshifter copying Heir checks for other
SHAPESHIFTERs, not other Heirs).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

CARDS_DIR = Path(__file__).resolve().parent.parent / "cards"

CHARACTER = "character"
INTRIGUE = "intrigue"


@dataclass(frozen=True)
class CardDef:
    id: int
    key: str
    kind: str
    ability: str


def _load() -> tuple[dict[int, CardDef], dict[str, CardDef]]:
    raw = yaml.safe_load((CARDS_DIR / "base.yaml").read_text())
    by_id: dict[int, CardDef] = {}
    by_key: dict[str, CardDef] = {}
    for c in raw["cards"]:
        d = CardDef(**c)
        assert d.id not in by_id and d.key not in by_key, f"duplicate card {d}"
        by_id[d.id] = d
        by_key[d.key] = d
    return by_id, by_key


CARDS, CARDS_BY_KEY = _load()

# Convenience ids used throughout the engine
ARCHER = CARDS_BY_KEY["ARCHER"].id
SOLDIER = CARDS_BY_KEY["SOLDIER"].id
SPY = CARDS_BY_KEY["SPY"].id
HEIR = CARDS_BY_KEY["HEIR"].id
SHAPESHIFTER = CARDS_BY_KEY["SHAPESHIFTER"].id
LORD = CARDS_BY_KEY["LORD"].id
ASSASSINATION = CARDS_BY_KEY["ASSASSINATION"].id
ROYAL_DECREE = CARDS_BY_KEY["ROYAL_DECREE"].id
AMBUSH = CARDS_BY_KEY["AMBUSH"].id
CONSPIRACY = CARDS_BY_KEY["CONSPIRACY"].id


def is_intrigue(card_id: int) -> bool:
    return CARDS[card_id].kind == INTRIGUE


def key(card_id: int) -> str:
    return CARDS[card_id].key
