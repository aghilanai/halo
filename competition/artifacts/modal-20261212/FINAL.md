# Final Modal evidence

The selected eight-B200 comparison passed all twelve required GPT-OSS EP1 reference points. Its stock judged gain is **1.0139003962568711×**, including both regressions and the point counted as neutral under the stock noise rule.

- [Unmodified stock report](final-allocator/comparison/report.txt) and [result](final-allocator/comparison/result.json).
- [Independent public-image audit](final-allocator/cpu-audit-independent-raw-audit.json): all 250 checks pass.
- [Archive index](final-allocator/archive-index.json): seven compressed archives preserve 426 comparison files, including capacity probes, warmups and measured launches. [Independent extraction verification](final-extraction.json) checks the exact member set, sizes and hashes.
- [Clean baseline reproduction](final-allocator/reproduce-base-exit.json) and [candidate reproduction](final-allocator/reproduce-head-exit.json): both commands passed at 2048×32. Their wall times are cached reproduction checks, not a paired throughput or cold-start benchmark.
- [Final cost and cleanup](final-cleanup/final-usage.json): recorded usage $527.28535667 at 2026-12-13 06:37:21 UTC; all owned apps stopped and the dedicated Volume deleted after evidence verification. The provider revised its meter downward; both snapshots and explicit accounting allowances are retained. These records are not a settled invoice.

`final-allocator/PACKAGE-MANIFEST.json` describes the frozen evidence package at handoff. Its `README.txt` records the earlier packaging-time state, when Volume deletion was still pending. The separate `final-cleanup` directory records the completed cleanup and has its own `SHA256.json` index.

The earlier [default-allocator capacity failure](failed-default-allocator/README.md) and [independent 1024×1 slowdown](smoke-1024x1-result.json) remain part of the evidence. They are not substituted into or removed from the selected fresh full-matrix comparison.

The final committed-source validation and anonymous public GitHub/Space receipt are linked from the submission write-up. Their verifiers are preserved here as `validate_final.py` and `verify_publication.py`. Raw evidence and the final package were separately scanned for secrets before publication.
