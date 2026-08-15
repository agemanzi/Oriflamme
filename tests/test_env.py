"""Whole-game invariants over random playouts, information hygiene, MCCFR smoke."""
import random
from collections import Counter

from oriflamme.core import actions as A
from oriflamme.core import engine as E
from oriflamme.core.config import load_variant
from oriflamme.core.state import CHANCE


def _random_game(cfg, rng):
    s = E.new_game(cfg)
    while not E.is_terminal(s):
        if s.to_act == CHANCE:
            a = rng.choice([o for o, _ in E.chance_outcomes(s)])
        else:
            a = rng.choice(E.legal_actions(s))
        E.apply(s, a)
    return s


def test_invariants_random_playouts():
    for variant in ("2p_micro", "2p_full", "3p_full", "5p_full"):
        cfg = load_variant(variant)
        rng = random.Random(hash(variant) & 0xFFFF)
        for _ in range(60):
            s = _random_game(cfg, rng)
            assert s.round == cfg.rounds
            ret = E.returns(s)
            assert abs(sum(ret)) < 1e-9
            for p in range(cfg.n_players):
                assert s.influence[p] >= 0
                assert len(s.hand[p]) == 1  # exactly one card never played
                everywhere = Counter(s.hand[p]) + Counter(s.removed[p]) + Counter(s.discard[p])
                for sl in s.queue:
                    if sl.owner == p:
                        everywhere += Counter(q.card for q in sl.stack)
                assert everywhere == Counter(cfg.deck), f"card leak for p{p}"


def test_info_string_hides_opponent_privates():
    cfg = load_variant("2p_micro")
    # Two worlds differing only in p1's removal draw: p0 must see no difference.
    s1, s2 = E.new_game(cfg), E.new_game(cfg)
    E.apply(s1, 0), E.apply(s2, 0)          # p0 draw identical
    E.apply(s1, 1), E.apply(s2, 2)          # p1 draw differs
    assert E.info_string(s1, 0) == E.info_string(s2, 0)
    assert E.info_string(s1, 1) != E.info_string(s2, 1)
    # p0 places two different cards at the same position: p1 sees no difference.
    a1, a2 = sorted({A.place(c, A.POS_FRONT) for c in s1.hand[0]})[:2]
    t1, t2 = s1.clone(), s1.clone()
    E.apply(t1, a1), E.apply(t2, a2)
    assert E.info_string(t1, 1) == E.info_string(t2, 1)
    assert E.info_string(t1, 0) != E.info_string(t2, 0)


def test_clone_independence():
    cfg = load_variant("3p_full")
    rng = random.Random(7)
    s = E.new_game(cfg)
    for _ in range(12):
        if E.is_terminal(s):
            break
        acts = ([o for o, _ in E.chance_outcomes(s)] if s.to_act == CHANCE
                else E.legal_actions(s))
        E.apply(s, rng.choice(acts))
    c = s.clone()
    snap = (list(s.influence), E.info_string(s, 0), len(s.queue))
    while not E.is_terminal(c):
        acts = ([o for o, _ in E.chance_outcomes(c)] if c.to_act == CHANCE
                else E.legal_actions(c))
        E.apply(c, rng.choice(acts))
    assert snap == (list(s.influence), E.info_string(s, 0), len(s.queue))


def test_mccfr_smoke():
    from oriflamme.agents.eval import duplicate_match
    from oriflamme.agents.mccfr import MCCFR, PolicyAgent
    from oriflamme.agents.base import RandomAgent

    cfg = load_variant("2p_micro")
    solver = MCCFR(cfg, seed=3)
    solver.run(300)
    assert len(solver.regret) > 50
    r = duplicate_match(cfg, [PolicyAgent(solver), RandomAgent()], n_games=40, seed=5)
    assert abs(r[0] + r[1]) < 1e-9          # zero-sum bookkeeping
    assert r[0] > -0.2                      # not losing badly to random
