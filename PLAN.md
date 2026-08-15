# Oriflamme RL Environment — Plan

An environment for the board game *Oriflamme* (Studio H, Adrien & Axel Hesling),
playable by RL agents, LLMs, and humans. Research target: **learned deception** in a
multiplayer imperfect-information game.

Rules reference: [`docs/Oriflamme_Rules_EN.pdf`](docs/Oriflamme_Rules_EN.pdf)

---

## 1. Why this game is a good research target

| Property | Consequence |
|---|---|
| **Fixed 6-round horizon**, 7 cards in hand, 6 played | Tiny episodes (~80 decision nodes at 3p). Full 3p game is a realistic Deep CFR target, not a stretch goal. |
| **Chance is root-only** (each player removes 3 of 10 at setup) | Beliefs only ever *narrow*. Every surprise is opponent-generated — no deck noise to disentangle from deception. |
| **New cards enter only at front or back** of the Queue | Positional signal is ~1 bit. Almost all bluffing bandwidth is in *which card* and *when*. Also constrains the public state space (deque-construction orders, not arbitrary permutations). |
| **Discards and eliminations are public** | Opponent hand belief is exactly computable from public info + uniform prior. |
| **Eliminating a face-down card reveals it** | Kills leak information to the whole table, and the killer can't price it in advance. This is the Ambush trap's engine. |
| **Revealing a Character is a permanent mandatory commitment** | A revealed Soldier must eliminate an adjacent card *every* round, including your own. The strategic core. |
| **3–5 players, general-sum** | Breaks the poker theory. Addressed via a 2p variant (§6). |

### Belief shrinkage

Each player removes 3 of 10 cards → C(10,3) = **120** possible removal sets. Every card
of theirs that becomes public rules out every set not containing it. Surviving sets after
seeing `k` distinct cards = C(10−k, 3):

| cards seen | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| consistent removal sets | 120 | 84 | 56 | 35 | 20 | 10 | 4 | 1 |

---

## 2. Architecture

**One rules spec → two implementations → N configs → 3 wrappers.**

```
                 ┌─ scalar Python engine  (oracle, readable, property-tested)
rules spec ──────┤
                 └─ batched NumPy engine  (workhorse; differential-tested vs oracle)
                        │
        ┌───────────────┼───────────────┐
        │               │               │
   OpenSpiel        PettingZoo      text / JSON
  (CFR, exploit.)   (PPO, RLlib)   (LLM + human + replay)
```

Variants are **config, not code**. Expansions (Alliance, Embers) are additional card
YAML — no engine change.

```yaml
# variants/3p_full.yaml
n_players: 3
deck: [ARCHER, SOLDIER, SPY, HEIR, SHAPESHIFTER, LORD,
       ASSASSINATION, ROYAL_DECREE, AMBUSH, CONSPIRACY]
remove_count: 3
hand_size: 7
rounds: 6
rule_flags: { ... }   # see §5
```

### Repo layout

```
oriflamme/
  core/
    state.py       # scalar engine — the oracle
    rules.py       # resolution loop, cursor arithmetic
    cards.py       # ability dispatch
    config.py      # variant loading
    batched.py     # NumPy batched engine
  cards/base.yaml
  variants/{2p_micro,2p_full,3p_full,5p_full}.yaml
  spiel/game.py    # pyspiel.register_game
  petting/env.py   # PettingZoo AEC
  view/
    log.py         # event log + expand-to-states
    term.py        # terminal renderer
    viewer.html    # single-file replay viewer
  agents/{random,greedy,ismcts}.py
  train/
tests/
  test_cursor.py       # property tests, §4
  test_differential.py # scalar vs batched
docs/Oriflamme_Rules_EN.pdf
```

---

## 3. State and actions

Plain ints, no objects — the scalar engine must stay portable to NumPy/JAX.

```python
n_players, round(0..5), first_player, phase, cursor, to_act
influence: [int]                                     # public
hand:      [[card_id]]   removed: [[card_id]]        # private, self-known
queue:     [Slot]  Slot = {owner, stack:[(card, face_up, tokens)]}  # top = last
discard:   [[card_id]]                               # public
```

Bounds: queue ≤ `n_players × 6` slots (30 at 5p), stack depth ≤ 6.

### Action space (~120 flat IDs, masked)

| Node | Actions |
|---|---|
| Placement | `card ∈ hand(≤7)` × (`{FRONT, BACK}` ∪ `{STACK_ON slot j : top of j is mine}`) → ≤ ~56 |
| Resolution | `{HIDE, REVEAL}` |
| Archer / Soldier / Spy / Shapeshifter target | ≤ 2–3 each |
| Assassination | any **uncovered** slot, ≤ ~20 |
| Royal Decree | two nodes: source slot, then destination gap |

Multi-part decisions are **always** split into separate nodes. Never a compound action.

### Observation

- Queue as a token sequence (owner as *relative seat*, card type or `UNKNOWN`, face-up
  flag, cover depth, token count, position).
- Globals: influence (relative seat order), round, first player, own hand multiset,
  own removed set.
- **Per-opponent 10-dim `P(holds card X)`** — fraction of publicly-consistent removal
  sets containing X. Exact under a uniform prior, cheap, model-free. Feed it; let the
  network learn only the behavioural correction on top.

---

## 4. The resolution cursor — the critical spec

Royal Decree exists *specifically* to make cards skip or repeat resolution, and
eliminations close gaps mid-pass. This is where the bugs live.

Cursor is an integer index `i` into the queue. Every mutation adjusts it:

| Mutation | Effect on `i` |
|---|---|
| remove slot at `j`, `j < i` | `i -= 1` |
| remove slot at `j`, `j == i` | unchanged — next card slides in, which *is* "continue with the following card" |
| remove slot at `j`, `j > i` | unchanged |
| insert slot at `j`, `j <= i` | `i += 1` |
| card at `i` finishes and survives | `i += 1` |
| `i >= len(queue)` | round over |

Royal Decree = remove-then-insert, applying both rows in order.

**A queue position is a stack, not a card.** Removing the top of a multi-card stack
leaves the slot in place — **no index shift** — and the newly exposed card resolves
immediately at the same `i` (with the hide/reveal choice if face down). Only *emptying*
a slot shifts indices. Conflating these silently breaks Assassination-on-top-of-Spy.

### Verified against the rulebook

- *Prevent resolution*: `[A, RD, B]`, `i=1`. Move B to front → remove j=2 (i=1),
  insert j=0 (i=2). `[B, A, RD]`, i=2 = RD. Discard RD at j=2==i → i=2 ≥ len.
  **B never resolves.** ✓
- *Double resolution*: `[A, RD, B]`, A already resolved, `i=1`. Move A behind RD →
  remove j=0 (i=0), insert j=2 (i=0). `[RD, B, A]`, i=0 = RD. Discard RD at j=0==i →
  i=0. **B resolves, then A resolves twice.** ✓

These two cases go in `tests/test_cursor.py` verbatim, plus property tests asserting
every card resolves at most once per round unless a Royal Decree moved it.

---

## 5. Card model and rule flags

**`name` and `ability` must be separate fields.** Shapeshifter copies an *ability* but
keeps its *name*, so a Shapeshifter copying Heir checks for other **Shapeshifters**.

```yaml
shapeshifter:
  type: character
  name: SHAPESHIFTER
  ability: COPY_ADJACENT_CHARACTER   # transient, refreshed each round
heir:
  type: character
  name: HEIR
  ability: GAIN_2_IF_NAME_UNIQUE     # counts revealed AND uncovered
```

Covered cards can neither be revealed, accumulate tokens, apply abilities, **nor be
targeted**.

### Rules genuinely unspecified — implement as named flags

The rulebook only covers a stack being uncovered by *self-discard*. These three are open:

| Flag | Default |
|---|---|
| `uncover_on_elimination_resolves` | Exposed card resolves only if the cursor hasn't passed its slot |
| `spy_may_target_zero_influence` | Legal, nets nothing |
| `mandatory_ability_no_target` | No-op |

A/B these once agents train — the first could measurably change Soldier valuation.

*(Ambush + Intrigue eliminator is not actually ambiguous: Assassination is discarded on
reveal anyway, so eliminator gains 1, Ambush owner gains 4, no double-discard.)*

---

## 6. Variant ladder

At n>2 there is no exploitability, no Nash guarantee, no best-response metric. So build a
2-player variant **nobody will ever play** — it's constant-sum, which restores the whole
theoretical toolbox.

| Variant | Purpose | Metric available |
|---|---|---|
| `2p-micro` (6 cards, remove 2, 4 rounds) | Correctness | **Exact** tabular CFR, ground-truth exploitability |
| `2p-full` (real deck, 6 rounds) | Validate the deep stack | Exploitability under function approximation |
| `3p-full` | The real game, cheapest | Tournaments + local best response only |
| `5p-full` | The real real game | As above |

If Deep CFR doesn't drive exploitability down on `2p-full`, it's broken — and you'd never
learn that training directly on 3p. Each rung tests something the next structurally cannot.

---

## 7. Algorithms

| # | Algorithm | Machine | Gives you |
|---|---|---|---|
| 1 | Random + greedy heuristic | Mac | Sanity floor, env shakedown |
| 2 | IS-MCTS | Mac | Strong **non-bluffing** baseline (strategy fusion). Its margin vs. later agents = the measured value of deception |
| 3 | Tabular CFR+ on `2p-micro` | Mac | **Proves the rules engine** |
| 4 | External-sampling MCCFR on `2p-full` | Mac → PC | First real agent. CPU-bound |
| 5 | R-NaD | PC | Model-free, least infrastructure. Primary pick |
| 6 | Deep CFR / ESCHER | PC | Poker-lineage alternative. Reserve if R-NaD stalls |
| 7 | Blueprint + endgame subgame solving | PC | 3p/5p. Rounds 5–6 solve **exactly** (2–3 cards in hand, ~26 nodes) — Pluribus recipe |
| 8 | PSRO (α-rank meta-solver) | PC | Principled n-player. Probably cut |

PPO self-play is a throwaway sanity check — don't invest in it. It collapses toward
deterministic policies, which in a bluffing game is exactly what a best-responder eats.

**5 and 6 are alternatives, not a sequence.** Pick one, keep the other in reserve.

### Machine split

- **Mac = everything without a neural net.** Steps 1–4 are CPU and hash tables.
- **PC (8 GB NVIDIA) = anything that trains a network.** Steps 5–8.

This is a real division of labour: a working agent *and* a proven-correct engine exist
before the PC does anything.

### Why not C++ / JAX (yet)

The network is ~2M params — 8 GB is 10× more than needed. The bottleneck is simulator
throughput on CPU. But:

- **R-NaD / PPO** need ~10⁸ steps → Python + multiprocessing does that in minutes.
- **CFR** needs ~10⁹ node visits via recursive tree traversal with hash-table infoset
  lookup — which is *not* a batched-env workload, so vectorisation doesn't help its
  bottleneck anyway.

So: scalar Python → batched NumPy (5–20×, debuggable) → JAX only if population-based
training at 5p makes throughput genuinely binding. The NumPy→JAX port is near-mechanical,
and by then the rules are frozen, which is when it's cheap and safe.

---

## 8. Network

~2M params. Small.

- Transformer encoder over ≤30 queue slots, 4–6 layers, `d_model` 192, 4–8 heads.
- Relative seat indexing throughout — always encode from the acting player's POV.
- Heads: masked policy (~120), per-player value vector, **plus auxiliary belief heads**.

**Auxiliary belief heads are the highest-leverage cheap win.** The simulator knows every
opponent's removed-3 and every face-down identity; players never do, not even post-game.
Free ground-truth labels. Predict both alongside policy and value. In hidden-information
games this reliably beats spending the same compute on more self-play, because it forces
the representation to actually *be* a belief state.

---

## 9. Evaluation

- **Exploitability** on 2p variants — the only real metric, and the reason to use OpenSpiel.
- **Local best response (LBR)** as cheap approximate exploitability at n>2.
- **Duplicate scoring.** Chance is root-only, so replay the *identical* removal sets with
  agents rotated through seats, duplicate-bridge style. Variance here is brutal (one Ambush
  trap is 4 points); without this you need ~10× the matches to separate agents differing by
  a few percent.
- **vs. IS-MCTS** — quantifies the value of bluffing.

### Deception metrics

Run a Bayesian observer alongside any match. Two independently measurable kinds:

- **Composition bluffing** — they're wrong about *what you hold at all*. You can credibly
  threaten an Assassination you removed at setup, and pay nothing.
- **Placement bluffing** — they're wrong about *which slot* holds which card.

Prediction worth testing: strong agents lean on composition bluffing early (belief wide)
and placement bluffing late (belief collapsed).

---

## 10. Logging and replay

**Log actions + seed, not states.** Tiny, canonical, and replaying it through the engine
is a free consistency test. A Python expand step turns the action log into per-step state
JSON for the viewer.

Replays are post-game, so the log contains *everything* — removed-3 and every face-down
identity. The viewer shows side by side:

- what was actually there
- what each player could infer at that moment (the Bayesian posterior)

That makes the replay the main instrument for the deception question, not a nice-to-have.

**Tier 1 — terminal renderer** (~50 lines, `rich`). Used 100× more than the pretty one.

```
R4 ▸ resolve    inf: R7 B5 G6
 [R?•2] [B:SOLDIER] [G?] [R:LORD] [B?•1]
              ▲ cursor
```

**Tier 2 — single-file HTML viewer.** Drop in a JSON log, step with arrow keys. No server,
no build. Plain JS — not Streamlit, not pygame.

---

## 11. Milestones

| M | Deliverable | Machine |
|---|---|---|
| M0 | Scalar rules engine + card YAML + cursor property tests | Mac |
| M1 | Event log + terminal renderer | Mac |
| M2 | OpenSpiel wrapper + `2p-micro` + **tabular CFR exploitability → ~0** | Mac |
| M3 | IS-MCTS + duplicate-scored tournament harness | Mac |
| M4 | Batched NumPy engine + differential test vs oracle | Mac |
| M5 | MCCFR on `2p-full` | Mac → PC |
| M6 | R-NaD (or Deep CFR/ESCHER) | PC |
| M7 | 3p/5p blueprint + endgame subgame solving | PC |
| M8 | HTML replay viewer with belief overlay | either |
| M9 | LLM harness (`render_prompt`, action validation, optional chat channel) | Mac |
| M10 | Human vs AI | Mac |

**M2 is the milestone.** Rules bugs almost always surface as exploitability that refuses
to converge. Everything before M2 is scaffolding; everything after it is research.

---

## 12. Known risks

| Risk | Mitigation |
|---|---|
| Scalar and batched engines drift | Differential test from day one, not later |
| `information_state_string` collision → silently broken agent | Serialise full public history + private info. Verbose but correct by construction. Don't compress early. CFR needs perfect recall |
| Royal Decree / stack cascade bugs | §4 spec + the two rulebook cases as literal tests |
| OpenSpiel build friction on Apple Silicon | Develop the pure-Python game on Mac (no C++ needed); build on the Linux box if it fights |
| No equilibrium guarantee at n>2 | Stated openly. 2p ladder carries the theory; Pluribus recipe carries the practice |

---

## 13. Communication axis (later)

`communication ∈ {none, structured, free_text}` over the same core:

- `none` — the RL setting. Deception is purely action-signalled.
- `structured` — small vocabulary of claims/accusations/promises. Learnable by RL, still
  gives cheap talk and lying. **The interesting middle nobody builds.**
- `free_text` — LLM playground and human-vs-AI.
