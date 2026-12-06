# Repository guide
CarDekho used-car price study: analysis code, outputs, and an ML agent configuration.
The entry point is `.agents/ml-orchestrator.agent.md`; specialist skills are in `.agents/skills/<name>/SKILL.md`.
Install with `python -m pip install -e .[dev]`; run stages with `python -m cardekho run all`.
Run checks with `ruff check .` and `pytest` (the full model run is `python -m cardekho run all`).
Gates: frame -> split -> baseline -> leakage -> test -> evidence; preserve analysis logic and reported results.
Write clear, descriptive commit messages for each logical change.
