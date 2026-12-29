# Contributing

1. Create a virtual environment and install dev tools:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```
2. Install pre-commit hooks (optional):
   ```powershell
   pre-commit install
   ```
3. Verify all checks before submitting a pull request:
   ```powershell
   ruff check src tests scripts
   mypy
   pytest --cov=gesture_snake --cov-fail-under=85
   ```
4. Keep commit messages concise one-line Conventional Commits (for example: `feat: add swipe cooldown tuning`).
