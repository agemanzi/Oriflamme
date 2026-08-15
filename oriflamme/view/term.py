"""Terminal renderer — plain ANSI, no deps."""
from __future__ import annotations

from ..core import cards as C
from ..core.state import PH_DONE, PH_PLACE, PH_RESOLVE, State

_COL = ["31", "34", "32", "33", "35"]  # R B G Y M
_ABBR = {"ARCHER": "AR", "SOLDIER": "SO", "SPY": "SP", "HEIR": "HE",
         "SHAPESHIFTER": "SH", "LORD": "LO", "ASSASSINATION": "AS",
         "ROYAL_DECREE": "RD", "AMBUSH": "AM", "CONSPIRACY": "CO"}
_PNAME = "RBGYM"


def _c(p: int, txt: str) -> str:
    return f"\x1b[{_COL[p]}m{txt}\x1b[0m"


def _slot(sl, reveal_hidden: bool) -> str:
    q = sl.top
    face = _ABBR[C.key(q.card)] if q.face_up else (
        f"({_ABBR[C.key(q.card)]})" if reveal_hidden else "??")
    tok = f"+{q.tokens}" if q.tokens else ""
    depth = f"/{len(sl.stack)}" if len(sl.stack) > 1 else ""
    return _c(sl.owner, f"[{_PNAME[sl.owner]}:{face}{tok}{depth}]")


def render(s: State, reveal_hidden: bool = False) -> str:
    ph = {PH_PLACE: "place", PH_RESOLVE: "resolve", PH_DONE: "END"}.get(s.phase, "setup")
    infl = " ".join(_c(p, f"{_PNAME[p]}{s.influence[p]}") for p in range(s.cfg.n_players))
    lines = [f"R{s.round + 1}/{s.cfg.rounds} {ph:8s} inf: {infl}"]
    if s.queue:
        row = " ".join(_slot(sl, reveal_hidden) for sl in s.queue)
        lines.append(" " + row)
        if s.phase == PH_RESOLVE and s.cursor < len(s.queue):
            # crude cursor marker: count visible width of preceding slots
            pre = sum(len(_strip(_slot(sl, reveal_hidden))) + 1 for sl in s.queue[: s.cursor])
            lines.append(" " + " " * pre + "^")
    else:
        lines.append(" (queue empty)")
    return "\n".join(lines)


def _strip(t: str) -> str:
    import re

    return re.sub(r"\x1b\[[0-9;]*m", "", t)
