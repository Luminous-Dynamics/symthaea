# Exact Boolean function ensemble (GeneGameBench v0.7)

This standalone research artifact exhaustively evaluates all 16^4 assignments
of two-input Boolean functions to a fixed four-node directed circulant network.

It is an exact synthetic pilot, not a BoolForge run or biological GRN dataset.

## Run

\`\`\`bash
python -m pip install -r requirements.txt
python function_uniform_exact_ensemble.py
python -m pytest -q tests
\`\`\`

The run writes one per-network CSV and one summary JSON to results/. Do not
commit the full CSV to Git history; retain its SHA-256 digest in the release
manifest when archiving a run.

## Limitations

The benchmark fixes one four-node topology, uses synchronous updates and
contains no biological measurement process or task-performance evaluation.
Use BoolForge for controlled function-uniform ensembles at larger scales.
