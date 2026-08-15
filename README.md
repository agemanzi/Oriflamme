# Oriflamme RL Environment

See [PLAN.md](PLAN.md). Quickstart:

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python -m oriflamme demo --variant 3p_full --xray
.venv/bin/python -m oriflamme mccfr --variant 2p_micro --iters 20000 --br
```

Simplification: influence-token supply treated as infinite (physical game: 70).

Rulebook: download the official PDF from https://studio-h-games.com/rules/Oriflamme/%5BOriflamme%5D_Rules_EN.pdf into docs/ (not committed - Studio H copyright).
