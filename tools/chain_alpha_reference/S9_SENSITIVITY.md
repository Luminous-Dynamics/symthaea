# Supplement S9 sensitivity audit

Run this from the directory:

    python -m unittest -v test_s9_sensitivity.py
    python s9_sensitivity.py --out s9-sensitivity-result.json

Only the Python standard library is required. The script uses 90-digit Decimal arithmetic and retains every row in the author's S9 table, including two configurations explicitly marked "not evaluated".

The report distinguishes:
- relative change from the selected model output;
- residuals against the three paper-cited direct experimental determinations;
- CODATA 2022, which is a recommended adjustment and not an independent fourth experiment.

The two author-highlighted alternatives within 1% of the selected output (ends swapped; commutator records survive X only) are **not** within 1% of measured alpha. Their inverse constants are approximately 135.8942 and 138.3479, many millions of the quoted standard uncertainties away from the paper-cited measurements.

The audit preserves the authors' stated reasons for excluding each variant. It does not claim the variants are equally physically admissible, infer misconduct, establish when model conventions were selected, or validate the Photon Conjecture.
