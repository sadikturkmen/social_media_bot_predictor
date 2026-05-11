# Generated Artifacts

This directory is the default output location for pipeline runs.

Typical generated files include scored CSVs, plots, batch prediction summaries, NLP model artifacts, and generated pitch materials. They are intentionally ignored in a clean repository because they can be reproduced from the pipeline and may be large or data-dependent.

Regenerate the main artifact bundle with:

```bash
python datathon_pipeline.py run --sample-size 200000
```

Regenerate jury batch predictions with:

```bash
python datathon_pipeline.py predict-csv jury_inputs/YARISMACI_TEST_GIRDISI.csv \
  --output artifacts/jury_predictions_YARISMACI_TEST_GIRDISI.csv
```
