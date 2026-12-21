# Changelog

All notable changes to this project are documented here.

This project follows [Semantic Versioning](https://semver.org/). While the
major version is `0`, the public API may still change between minor releases.

## 0.1.0 — unreleased

First release published to PyPI.

### Added

- Binary wheels for Linux (x86_64 and aarch64), macOS (arm64 and x86_64),
  and Windows (AMD64), on CPython 3.12 and 3.13.
- `pdf_estimator.__version__`, read from installed package metadata.
- An optional `plot` extra for matplotlib-based plotting.

### Changed

- The distribution name is `pdf-estimator`. The import name remains
  `pdf_estimator`.
- matplotlib is an optional dependency. Install `pdf-estimator[plot]` to use
  `plot`, `pairplot`, or `pairplot_integrate`.
- `numpy>=2.0` is required because the library uses `np.trapezoid`.
