"""CLI: python -m oriflamme <demo|mccfr|replay> [...]"""
from __future__ import annotations

import argparse
import random
import time

from .agents.base import GreedyAgent, RandomAgent
from .core import engine as E
from .core.actions import action_name
from .core.config import load_variant
from .core.state import CHANCE
from .view import log as vlog
from .view.term import render


def cmd_demo(args):
    cfg = load_variant(args.variant)
    rng = random.Random(args.seed)
    agents = [GreedyAgent() if args.greedy else RandomAgent()] * cfg.n_players
    s = E.new_game(cfg)
    while not E.is_terminal(s):
        if s.to_act == CHANCE:
            E.apply(s, rng.choice([o for o, _ in E.chance_outcomes(s)]))
            continue
        a = agents[s.to_act].act(s, rng)
        print(render(s, reveal_hidden=args.xray))
        print(f"  P{s.to_act}: {action_name(a)}\n")
        E.apply(s, a)
    print(render(s, reveal_hidden=True))
    print(f"scores (influence, queue cards): {E.scores(s)}  returns: {E.returns(s)}")


def cmd_mccfr(args):
    from .agents.best_response import exploitability
    from .agents.eval import duplicate_match
    from .agents.mccfr import MCCFR, PolicyAgent

    cfg = load_variant(args.variant)
    solver = MCCFR(cfg, seed=args.seed)
    t0 = time.time()
    step = max(1, args.iters // 10)
    for done in range(0, args.iters, step):
        solver.run(min(step, args.iters - done))
        print(f"  iter {solver.iterations:>7}  infosets={len(solver.regret):>7}  "
              f"{time.time() - t0:6.1f}s")
    pa = PolicyAgent(solver)
    for name, opp in [("random", RandomAgent()), ("greedy", GreedyAgent())]:
        r = duplicate_match(cfg, [pa, opp], n_games=args.eval_games, seed=1)
        print(f"MCCFR vs {name:<6}: mean payoff {r[0]:+.3f} (opp {r[1]:+.3f}) "
              f"over {args.eval_games}x{cfg.n_players} duplicate games")
    if args.br:
        print("exact best response (full tree walk — minutes on 2p_micro) ...")
        t0 = time.time()
        b0, b1, expl = exploitability(cfg, solver.avg_policy)
        print(f"BR0={b0:+.4f} BR1={b1:+.4f}  exploitability={expl:.4f}  "
              f"({time.time() - t0:.0f}s)")
    if args.save:
        solver.save(args.save)
        print(f"policy saved to {args.save}")


def cmd_replay(args):
    for s, actor, a in vlog.replay(args.path):
        if actor is None:
            print(render(s, reveal_hidden=True))
            print(f"final: {E.scores(s)}")
        elif actor != CHANCE:
            print(render(s, reveal_hidden=args.xray))
            print(f"  P{actor}: {action_name(a)}\n")


def main():
    ap = argparse.ArgumentParser(prog="oriflamme")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="play one game with baseline agents")
    d.add_argument("--variant", default="3p_full")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--greedy", action="store_true")
    d.add_argument("--xray", action="store_true", help="show face-down cards")
    d.set_defaults(fn=cmd_demo)

    m = sub.add_parser("mccfr", help="train external-sampling MCCFR (2p)")
    m.add_argument("--variant", default="2p_micro")
    m.add_argument("--iters", type=int, default=20000)
    m.add_argument("--eval-games", type=int, default=500)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--br", action="store_true", help="exact exploitability (slow)")
    m.add_argument("--save", default="")
    m.set_defaults(fn=cmd_mccfr)

    r = sub.add_parser("replay", help="replay a saved game log")
    r.add_argument("path")
    r.add_argument("--xray", action="store_true")
    r.set_defaults(fn=cmd_replay)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
