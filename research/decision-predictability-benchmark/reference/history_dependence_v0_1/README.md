# ORSE-14 history-dependence fixture v0.1

This is a language-neutral, deterministic known-answer corpus for the finite history-conditional evidence primitive.

Run the Python reference checks from the repository root:

```bash
python3 -m unittest discover -s research/decision-predictability-benchmark/reference -p 'test_*.py' -v
```

The five cases cover deterministic duplicate evidence, common-mode shared noise, genuinely independent complementary measurements, an unmodeled history, and a zero-likelihood sequence. A correct implementation must not always abstain: it must preserve the real incremental information in the independent control while abstaining/failing closed on unsupported histories.

The v0.1 corpus is synthetic and categorical. It is not a real sensor dataset and does not establish likelihood calibration. It deliberately records future action/configuration and evidence-lineage fields as schema gaps; these must be added before using the corpus for sequential planner/EVSI integration or production evidence authority.
