# PDOM v0.7 change-impact kit

This subpackage contains a synthetic dependency model and a fail-closed evaluator that identifies evidence and claims affected by declared process, material, method, calibration or data-adapter changes.

Run:

\`\`\`bash
python3 change_impact/pdom_change_impact_v0_1.py \\
  --model change_impact/fixtures/qualification_model.synthetic.json \\
  --change change_impact/fixtures/change_substrate_lot.synthetic.json
python3 -m unittest discover -s change_impact/tests -v
\`\`\`

For optional JSON Schema checks:

\`\`\`bash
python3 -m pip install -r change_impact/requirements.txt
\`\`\`

A successful result is IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED. It never means that an affected claim has been requalified or that an unaffected claim remains qualified. The model is synthetic and must be replaced by an externally reviewed dependency model before real use.
