# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Unit tests for the driver library's comparison, ULP and error-statistics code (#20).
- NumPy `log_softmax` control and `log_softmax_llm_buggy`, where taking the log after softmax can yield `-inf` (#25; [#42](https://github.com/skelf-labs/gpuemu-corpus/pull/42), thanks @k48561276-a11y).

### Fixed

- On Python 3.14, `--help` now displays `95% confidence intervals` for `--ci` in `p1_table.py`, `p2_calibrate.py`, and `p3_strategy_table.py` ([#45](https://github.com/skelf-labs/gpuemu-corpus/pull/45), thanks @sharmao07).
- `relu_triton` propagates NaN like its reference (it returned 0). Elementwise controls are checked on NaN and Inf inputs (#24; [#41](https://github.com/skelf-labs/gpuemu-corpus/pull/41), thanks @k48561276-a11y).

## [0.2.0] - 2026-12-24

### Changed

- The `Documentation` project URL in `pyproject.toml` points to the docs site, https://skelf-labs.github.io/gpuemu-corpus/, instead of the old documentation host.
- CITATION.cff gains `date-released` (v0.1.1) and `url` (the docs site); the README ends with a "More from Skelf Labs" section and links the integrations and the contributor track near the top.

### Added

- Docs site at https://skelf-labs.github.io/gpuemu-corpus/ (MkDocs Material, `documentation/`, deployed by `.github/workflows/docs.yml`; `mkdocs build --strict` on every pull request): the README, driver contract, KernelBench export, claims ledger and changelog, plus an API reference for `gpuemu_corpus` generated with mkdocstrings.
- Analysis tables report 95% confidence intervals with `--ci` (Wilson per op, cluster bootstrap across ops); the default output is unchanged (#26; [#36](https://github.com/skelf-labs/gpuemu-corpus/pull/36), thanks @atirupati7).
- Export the corpus as KernelBench-format problems, so other harnesses can score their oracles on it: `python -m gpuemu_corpus.export kernelbench`, extra `kernelbench`, [`docs/kernelbench.md`](docs/kernelbench.md) (#37). The `kernelbench` extra installs torch on Python 3.11+ only (torch's `filelock` dependency has no fixed release for 3.10); the lock has `filelock` 4.7.0.

### Fixed

- The local oracle compares NaN and Inf with the reference element-wise, as gpuemu's validator does since gpuemu#93: paired NaNs and equal signed infinities count as exact, and a mismatch still counts once (#38; [#40](https://github.com/skelf-labs/gpuemu-corpus/pull/40), thanks @k48561276-a11y).

## [0.1.1] - 2026-12-24

### Fixed

- `scripts/check_receipts.py` exits 2 with a clear message on bad arguments or a missing
  `summary.json`, keeping 1 for real mismatches (#11; [#34](https://github.com/skelf-labs/gpuemu-corpus/pull/34), thanks @atirupati7).
- Drivers exit with code 2 when a `--kernels` name matches no op, instead of silently
  skipping it (#17; [#35](https://github.com/skelf-labs/gpuemu-corpus/pull/35), thanks @gravion-ux).
- `analysis/p2_calibrate.py` reads every run under `data/`, not only directories named
  `run-*` (#9; [#13](https://github.com/skelf-labs/gpuemu-corpus/pull/13), thanks @atirupati7).
- P2 calibration maps all 10 buggy variants to their controls; matmul, attention and
  flash-attention buggy ops were previously treated as controls
  (#10; [#14](https://github.com/skelf-labs/gpuemu-corpus/pull/14), thanks @atirupati7).

### Changed

- CI actions updated (#7).

## [0.1.0] - 2026-12-23

First tagged release.

### Added

- The 26-op GPU-kernel corpus (16 correct controls and 10 LLM-style buggy
  variants), each with `meta.json`, an fp64 reference and the kernel under test,
  packaged as `gpuemu_corpus` (the drivers default `--corpus` to it).
- Experiment drivers and analysis scripts that regenerate the tables behind the
  gpuemu papers P1 to P4, plus a replay tool.
- A CPU PTX oracle for the Triton kernels (`drivers/p1_llm_kernels.py --oracle ptx`).
- Receipts for the published per-op verdicts and tables (`results/`), a CPU re-run
  that CI reproduces on every push, and `CLAIMS.md`.
- `docs/CONTRACT.md` for the drivers, their outputs and `meta.json`.
- A CPU-only test suite, `uv.lock`-pinned dependencies, `CITATION.cff` and
  `SECURITY.md`.

[Unreleased]: https://github.com/skelf-labs/gpuemu-corpus/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/skelf-labs/gpuemu-corpus/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/skelf-labs/gpuemu-corpus/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/skelf-labs/gpuemu-corpus/releases/tag/v0.1.0
