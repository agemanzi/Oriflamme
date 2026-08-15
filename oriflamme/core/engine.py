"""Oriflamme rules engine (scalar oracle).

Cursor mutation rules (PLAN.md §4):
  remove slot j:  j < i -> i -= 1;  j == i -> unchanged;  j > i -> unchanged
  insert slot j:  j <= i -> i += 1
  card at i finishes and survives -> i += 1
  i >= len(queue) -> round over

A queue position is a stack, not a card: removing the top of a multi-card
stack leaves the slot in place (no shift); the newly exposed card resolves
immediately at the same i if the cursor is there.
"""
from __future__ import annotations

from itertools import combinations
from math import comb

from . import actions as A
from . import cards as C
from .state import CHANCE, PH_DONE, PH_PLACE, PH_RESOLVE, PH_SETUP, QCard, Slot, State


def new_game(cfg) -> State:
    return State.new(cfg)


# ---------------------------------------------------------------- observation
def _pub(s: State, txt: str, **ev):
    for o in s.obs:
        o.append(txt)
    if s.track_events:
        s.events.append(ev or {"t": txt})


def _prv(s: State, p: int, txt: str):
    s.obs[p].append(txt)


def info_string(s: State, p: int) -> str:
    """Exactly what player p has observed (perfect recall by construction)."""
    return f"{p}|" + ";".join(s.obs[p])


def current_player(s: State) -> int:
    return s.to_act


def is_terminal(s: State) -> bool:
    return s.phase == PH_DONE


# ---------------------------------------------------------------- chance
def _combos(cfg) -> list[tuple[int, ...]]:
    return list(combinations(cfg.deck, cfg.remove_count))


def chance_outcomes(s: State) -> list[tuple[int, float]]:
    assert s.to_act == CHANCE
    n = comb(len(s.cfg.deck), s.cfg.remove_count)
    p = 1.0 / n
    return [(i, p) for i in range(n)]


# ---------------------------------------------------------------- legal actions
def legal_actions(s: State) -> list[int]:
    if s.phase == PH_SETUP:
        return [i for i, _ in chance_outcomes(s)]
    if s.phase == PH_PLACE:
        return _legal_place(s)
    if s.phase == PH_RESOLVE:
        return _legal_resolve(s)
    return []


def _legal_place(s: State) -> list[int]:
    p = s.to_act
    if s.queue:
        pos = [A.POS_FRONT, A.POS_BACK] + [
            A.POS_STACK_BASE + j for j, sl in enumerate(s.queue) if sl.owner == p
        ]
    else:
        pos = [A.POS_FRONT]  # empty queue: FRONT == BACK, keep one
    return [A.place(c, po) for c in sorted(set(s.hand[p])) for po in pos]


def _legal_resolve(s: State) -> list[int]:
    f = s.pending[-1]
    k = f["k"]
    if k == "hr":
        return [A.HIDE, A.REVEAL]
    if k == "arch":
        return [A.ARCHER_FIRST] + ([A.ARCHER_LAST] if len(s.queue) > 1 else [])
    if k == "gap":
        return [A.gap(g) for g in range(len(s.queue) + 1)]
    if k == "tgt":
        return [A.tslot(j) for j in f["targets"]]
    raise AssertionError(f"unknown frame {k}")


# ---------------------------------------------------------------- apply
def apply(s: State, a: int) -> None:
    assert not is_terminal(s)
    if s.phase == PH_SETUP:
        _apply_chance(s, a)
    elif s.phase == PH_PLACE:
        _apply_place(s, a)
    else:
        _apply_resolve(s, a)


def _apply_chance(s: State, a: int) -> None:
    p = s.setup_done
    removed = _combos(s.cfg)[a]
    s.removed[p] = sorted(removed)
    s.hand[p] = sorted(set(s.cfg.deck) - set(removed))
    _prv(s, p, f"H{','.join(map(str, s.hand[p]))}")
    if s.track_events:
        s.events.append({"t": "deal", "p": p, "hand": s.hand[p], "removed": s.removed[p]})
    s.setup_done += 1
    if s.setup_done == s.cfg.n_players:
        s.phase = PH_PLACE
        s.to_act = s.first_player
    # else: to_act stays CHANCE for the next player's draw


def _apply_place(s: State, a: int) -> None:
    p = s.to_act
    card, pos = A.place_decode(a)
    s.hand[p].remove(card)
    if pos == A.POS_FRONT and s.queue:
        s.queue.insert(0, Slot(p, [QCard(card)]))
        posd = "F"
    elif pos == A.POS_FRONT or pos == A.POS_BACK:
        s.queue.append(Slot(p, [QCard(card)]))
        posd = "B" if s.queue[:-1] else "F"
    else:
        j = pos - A.POS_STACK_BASE
        assert s.queue[j].owner == p, "may only stack on own family"
        s.queue[j].stack.append(QCard(card))  # covers the card and its tokens
        posd = f"S{j}"
    _pub(s, f"P{p}@{posd}", t="place", p=p, pos=posd, card=card)
    _prv(s, p, f"C{card}")
    s.place_done += 1
    if s.place_done == s.cfg.n_players:
        s.phase = PH_RESOLVE
        s.cursor = 0
        _resolve_loop(s)
    else:
        s.to_act = (p + 1) % s.cfg.n_players


# ---------------------------------------------------------------- resolution
def _resolve_loop(s: State) -> None:
    """Advance until a decision is needed, the round ends, or the game ends."""
    while s.phase == PH_RESOLVE and not s.pending:
        if s.cursor >= len(s.queue):
            _end_round(s)
            return
        slot = s.queue[s.cursor]
        qc = slot.top
        if not qc.face_up:
            s.pending.append({"k": "hr", "qc": qc})
            s.to_act = slot.owner
            return
        # face-up character from a previous round: ability is mandatory
        _begin_ability(s, qc, C.CARDS[qc.card].ability, slot.owner)


def _apply_resolve(s: State, a: int) -> None:
    f = s.pending.pop()
    qc = f["qc"]
    owner = s.queue[s.cursor].owner
    _pub(s, f"A{s.to_act}@{s.cursor}:{a}", t="act", p=s.to_act, cursor=s.cursor, a=a)

    if f["k"] == "hr":
        if a == A.HIDE:
            qc.tokens += 1  # from the supply
            s.cursor += 1  # survived
        else:
            _reveal(s, qc, owner)
    elif f["k"] == "arch":
        j = 0 if a == A.ARCHER_FIRST else len(s.queue) - 1
        _eliminate(s, j, f["owner"])
        _after_ability(s, qc)
    elif f["k"] == "tgt":
        _apply_target(s, f, A.tslot_decode(a))
    elif f["k"] == "gap":
        g = A.gap_decode(a)
        s.queue.insert(g, Slot(f["mowner"], [f["moved"]]))
        if g <= s.cursor:  # insert at j <= i -> i += 1
            s.cursor += 1
        _after_ability(s, qc)  # discards the Decree, cascades exposure
    _resolve_loop(s)


def _reveal(s: State, qc: QCard, owner: int) -> None:
    qc.face_up = True
    _pub(s, f"X{s.cursor}:{qc.card}", t="reveal", p=owner, cursor=s.cursor, card=qc.card)
    if qc.card == C.AMBUSH:
        qc.tokens = 0  # accumulated tokens are the bait: lost to the supply
    elif qc.card == C.CONSPIRACY:
        s.influence[owner] += 2 * qc.tokens  # gain them, then as much again
        qc.tokens = 0
    else:
        s.influence[owner] += qc.tokens
        qc.tokens = 0
    _begin_ability(s, qc, C.CARDS[qc.card].ability, owner)


def _begin_ability(s: State, qc: QCard, ability: str, owner: int) -> None:
    """Apply an ability at the cursor slot. Instant abilities finish here;
    abilities needing a target push a decision frame. `qc` is the resolving
    card — for a Shapeshifter copy it is still the Shapeshifter (name rule)."""
    i = s.cursor
    if ability == "GAIN2_IF_NAME_UNIQUE":
        name = C.key(qc.card)
        n_same = sum(
            1 for sl in s.queue if sl.top.face_up and C.key(sl.top.card) == name
        )
        if n_same == 1:  # only itself: revealed AND uncovered namesakes block
            s.influence[owner] += 2
        _after_ability(s, qc)
    elif ability == "GAIN_PER_ADJACENT_FAMILY":
        adj = [j for j in (i - 1, i + 1) if 0 <= j < len(s.queue)]
        s.influence[owner] += 1 + sum(1 for j in adj if s.queue[j].owner == owner)
        _after_ability(s, qc)
    elif ability == "AMBUSH":
        s.influence[owner] += 1  # consolation; tokens already discarded
        _after_ability(s, qc)
    elif ability == "DOUBLE_TOKENS":
        _after_ability(s, qc)  # payout handled at reveal
    elif ability == "ELIMINATE_EDGE":
        s.pending.append({"k": "arch", "qc": qc, "owner": owner})
        s.to_act = owner
    elif ability == "ELIMINATE_ADJACENT":
        targets = [j for j in (i - 1, i + 1) if 0 <= j < len(s.queue)]
        _push_tgt(s, qc, owner, "elim", targets)
    elif ability == "STEAL_ADJACENT":
        targets = [j for j in (i - 1, i + 1) if 0 <= j < len(s.queue)]
        _push_tgt(s, qc, owner, "steal", targets)
    elif ability == "ELIMINATE_ANY":
        _push_tgt(s, qc, owner, "elim", list(range(len(s.queue))))
    elif ability == "COPY_ADJACENT":
        targets = [
            j
            for j in (i - 1, i + 1)
            if 0 <= j < len(s.queue)
            and s.queue[j].top.face_up
            and C.CARDS[s.queue[j].top.card].kind == C.CHARACTER
        ]
        _push_tgt(s, qc, owner, "copy", targets)
    elif ability == "MOVE_CARD":
        targets = [j for j in range(len(s.queue)) if j != i]
        _push_tgt(s, qc, owner, "move_src", targets)
    else:
        raise AssertionError(f"unknown ability {ability}")


def _push_tgt(s: State, qc: QCard, owner: int, mode: str, targets: list[int]) -> None:
    if not targets:  # mandatory ability with no legal target: no-op (flag)
        _after_ability(s, qc)
        return
    s.pending.append({"k": "tgt", "qc": qc, "owner": owner, "mode": mode, "targets": targets})
    s.to_act = owner


def _apply_target(s: State, f: dict, j: int) -> None:
    qc, owner, mode = f["qc"], f["owner"], f["mode"]
    if mode == "elim":
        _eliminate(s, j, owner)
        _after_ability(s, qc)
    elif mode == "steal":
        victim = s.queue[j].owner
        if victim != owner and s.influence[victim] > 0:
            s.influence[victim] -= 1
            s.influence[owner] += 1
        _after_ability(s, qc)
    elif mode == "copy":
        copied = s.queue[j].top.card
        ability = C.CARDS[copied].ability
        if ability == "COPY_ADJACENT":  # copying a Shapeshifter has no effect
            _after_ability(s, qc)
        else:
            _begin_ability(s, qc, ability, owner)  # qc stays the Shapeshifter
    elif mode == "move_src":
        slot = s.queue[j]
        moved = slot.stack.pop()
        if not slot.stack:
            del s.queue[j]
            if j < s.cursor:  # remove slot j < i -> i -= 1
                s.cursor -= 1
        s.pending.append(
            {"k": "gap", "qc": qc, "owner": owner, "moved": moved, "mowner": slot.owner}
        )
        s.to_act = owner
    else:
        raise AssertionError(mode)


def _after_ability(s: State, qc: QCard) -> None:
    """The resolving card finished its ability. If it survived at the cursor:
    Intrigues are discarded (exposing what they covered); Characters advance
    the cursor. If it is gone (self-elimination, Ambush trap), the cursor
    stays: an exposed card resolves at the same i, or the next slot slid in."""
    if s.cursor < len(s.queue) and s.queue[s.cursor].top is qc:
        if C.is_intrigue(qc.card):
            _discard_top_at_cursor(s)
        else:
            s.cursor += 1


def _discard_top_at_cursor(s: State) -> None:
    slot = s.queue[s.cursor]
    qc = slot.stack.pop()
    s.discard[slot.owner].append(qc.card)
    _pub(s, f"D{s.cursor}:{qc.card}", t="discard", p=slot.owner, card=qc.card)
    if not slot.stack:
        del s.queue[s.cursor]  # remove at j == i -> i unchanged (next slides in)
    # else: exposed card resolves at the same i (rulebook Assassination->Spy)


def _eliminate(s: State, j: int, by_player: int) -> None:
    """Eliminate the top card of slot j. Eliminator always gains 1. Face-down
    victims are revealed, their tokens lost. Ambush trap: if the victim is an
    opponent's Ambush, the eliminating card (always the resolving card, i.e.
    the top of the cursor slot — for copied abilities, the Shapeshifter) is
    discarded and the Ambush owner gains 4."""
    slot = s.queue[j]
    qc = slot.stack.pop()
    victim_owner = slot.owner
    _pub(
        s,
        f"E{j}:{qc.card}",
        t="eliminate",
        j=j,
        card=qc.card,
        owner=victim_owner,
        by=by_player,
        was_hidden=not qc.face_up,
    )
    s.discard[victim_owner].append(qc.card)
    s.influence[by_player] += 1
    if not slot.stack:
        del s.queue[j]
        if j < s.cursor:  # remove slot j < i -> i -= 1
            s.cursor -= 1
    if qc.card == C.AMBUSH and victim_owner != by_player:
        s.influence[victim_owner] += 4
        _pub(s, "T!", t="ambush_trap", victim=by_player, owner=victim_owner)
        _discard_top_at_cursor(s)  # the trap discards the eliminating card


# ---------------------------------------------------------------- round / end
def _end_round(s: State) -> None:
    s.round += 1
    if s.round == s.cfg.rounds:
        s.phase = PH_DONE
        s.to_act = CHANCE
        return
    s.first_player = (s.first_player + 1) % s.cfg.n_players
    s.phase = PH_PLACE
    s.to_act = s.first_player
    s.place_done = 0
    _pub(s, f"R{s.round}", t="round", r=s.round)


def scores(s: State) -> list[tuple[int, int]]:
    """(influence, cards still in queue) — the tiebreak order."""
    return [(s.influence[p], s.queue_cards(p)) for p in range(s.cfg.n_players)]


def returns(s: State) -> list[float]:
    """Constant-sum payoff: k co-winners (after tiebreak) share the pot.
    winner +1, losers -1/(n-1); full tie -> all 0."""
    assert is_terminal(s)
    n = s.cfg.n_players
    sc = scores(s)
    best = max(sc)
    k = sc.count(best)
    win = (n - k) / (k * (n - 1))
    lose = -1.0 / (n - 1)
    return [win if sc[p] == best else lose for p in range(n)]
