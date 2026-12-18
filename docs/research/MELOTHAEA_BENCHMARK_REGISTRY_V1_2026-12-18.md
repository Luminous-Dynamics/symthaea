# Melothaea benchmark registry v1

Owner: [MEL-BENCH-001 / #10417](https://github.com/Luminous-Dynamics/symthaea/issues/10417)  
Date: 2026-12-18

## Paradigm shift

Benchmarks are evidence contracts, not leaderboard rows. Every comparison should bind task, dataset, split, rights, scorer, metric and denominator, model, preprocessing, prompt/retry policy, resource budget, actual resource observations and claim ceiling.

The registry separates:
1. Benchmark profile and protocol.
2. Exact execution receipt.
3. External research benchmark catalog.
4. Commercial product capability catalog.

Paper-reported, maintainer-verified, independently reproduced and protocol-only results remain distinct. Product capabilities are never numeric benchmark scores.

## Current comparator priorities

MusicListenBench: separate clean-pair accuracy, sound-only STAY false-flips, and real-performance judgments.

TAG-Bench: separate mIoU, Recall@IoU>=0.7 and one-to-many count accuracy.

MusTBench and MusicGroundingBench have distinct task families and reference regimes; synthetic symbolic alignment is not real-performer generalization.

Lyria 4 (announced 2026-12-15) and Suno Studio 2.0 are product comparators, not benchmark score rows.

## Acceptance

- Wrong profile, split, scorer and policy substitutions reject.
- Missing required resource observations are not zero.
- Actual resource overruns reject.
- Failures, timeouts and abstentions remain visible without score artifacts.
- External evaluation is blocked until rights purpose permits it.
- Product capabilities cannot enter numeric leaderboard aggregates.

## Claim ceiling

The registry creates reproducible metadata and fail-closed validation controls. It does not prove model superiority, authenticate provider execution, establish annotation reliability or replace external benchmark-native scorers.
