# Development Notes

The current codebase keeps the original competition pipeline in `datathon_pipeline.py` and exposes it through a small package facade under `src/datastar_risk/`.

This is intentional for the first cleanup phase:

- preserve the exact competition behavior,
- add tests and evaluation before refactoring internals,
- make future extraction work measurable.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## Checks

```bash
python -m py_compile datathon_pipeline.py run_smoke_tests.py scripts/evaluate_jury_predictions.py
python run_smoke_tests.py
python -m pytest
```

If the local answer key is available:

```bash
python scripts/evaluate_jury_predictions.py \
  artifacts/jury_predictions_YARISMACI_TEST_GIRDISI.csv \
  jury_inputs/JURI_CEVAP_ANAHTARI.csv
```

## Refactor Order

Refactor in this order to keep behavior stable:

1. Move constants and model thresholds into `src/datastar_risk/config.py`.
2. Extract text normalization and feature extraction.
3. Extract content risk rules and reason-code generation.
4. Extract author and coordination scoring.
5. Extract artifact and plotting builders.
6. Keep CLI behavior compatible after each step.

Run smoke tests and jury evaluation after every extraction.
