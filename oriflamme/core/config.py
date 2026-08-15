"""Variant configuration. Variants are config, not code (PLAN.md §2)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .cards import CARDS_BY_KEY

VARIANTS_DIR = Path(__file__).resolve().parent.parent / "variants"

# Named flags for the rules the rulebook leaves unspecified (PLAN.md §5).
# Only the defaults are implemented; the engine refuses other values so a config
# can never silently mean something the code doesn't do.
DEFAULT_FLAGS = {
    # Exposed card resolves only if the cursor hasn't passed its slot
    # (emergent from the positional cursor mechanics).
    "uncover_on_elimination_resolves": "not_passed",
    "spy_zero_influence_target": "legal_noop",
    "mandatory_ability_no_target": "noop",
}


@dataclass(frozen=True)
class Variant:
    name: str
    n_players: int
    deck: tuple[int, ...]  # card ids, sorted
    remove_count: int
    hand_size: int
    rounds: int
    rule_flags: dict = field(default_factory=lambda: dict(DEFAULT_FLAGS))

    def __post_init__(self):
        assert 2 <= self.n_players <= 5
        assert len(set(self.deck)) == len(self.deck), "deck must be distinct cards"
        assert self.hand_size == len(self.deck) - self.remove_count
        # Real structure: one card is never played (7 hand / 6 rounds).
        assert self.rounds == self.hand_size - 1
        for k, v in self.rule_flags.items():
            assert DEFAULT_FLAGS.get(k) == v, f"rule flag {k}={v} not implemented"

    @property
    def max_slots(self) -> int:
        return self.n_players * self.rounds


def load_variant(name_or_path: str) -> Variant:
    p = Path(name_or_path)
    if not p.exists():
        p = VARIANTS_DIR / f"{name_or_path}.yaml"
    raw = yaml.safe_load(p.read_text())
    deck = tuple(sorted(CARDS_BY_KEY[k].id for k in raw["deck"]))
    flags = dict(DEFAULT_FLAGS)
    flags.update(raw.get("rule_flags", {}))
    return Variant(
        name=raw["name"],
        n_players=raw["n_players"],
        deck=deck,
        remove_count=raw["remove_count"],
        hand_size=raw["hand_size"],
        rounds=raw["rounds"],
        rule_flags=flags,
    )
