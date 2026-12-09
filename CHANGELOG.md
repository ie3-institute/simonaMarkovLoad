# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-08

### Fixed
- Exported models contain the package version instead of `git:unknown`
- `training_data.time_range` is now written to the exported JSON
- `input.interval_minutes` other than 15 is rejected, since the buckets are based on quarter hours
- Files without positive mean power raise a clear error with `input.normalization: per_file_energy` instead of producing invalid values

## [0.1.0] - 2026-12-08

### Added
- `CODEOWNERS` file and dependabot automation [#7](https://github.com/ie3-institute/simonaMarkovLoad/issues/7)
- Added full Markov-model pipeline [#10](https://github.com/ie3-institute/simonaMarkovLoad/issues/10)
- Added GMM feature to project [#12](https://github.com/ie3-institute/simonaMarkovLoad/issues/12)
- Added `JSON` export and improve simulation robustness [#27](https://github.com/ie3-institute/simonaMarkovLoad/issues/27)
- Per-file constant load triples stored in `constant_loads.yml`, mapped by CSV file stem [#125](https://github.com/ie3-institute/simonaMarkovLoad/issues/125)
- Optional pooled training: `input.pools: true` trains one model per `data/` subdirectory and exports one PSDM JSON per pool [#127](https://github.com/ie3-institute/simonaMarkovLoad/issues/127)
- `dropped_missing_values` metadata counter on the loader output

### Fixed
- Transition counts are now computed per source file and aggregated, preventing spurious cross-household transitions [#83](https://github.com/ie3-institute/simonaMarkovLoad/issues/83)
- `skiprows` is now read from config instead of being hardcoded [#83](https://github.com/ie3-institute/simonaMarkovLoad/issues/83)
- Transitions are only counted between consecutive time steps, gaps in the data are skipped [#172](https://github.com/ie3-institute/simonaMarkovLoad/issues/172)
- Empty transition rows use the states reached in the bucket instead of a self-loop, so that states without data can't trap the chain [#172](https://github.com/ie3-institute/simonaMarkovLoad/issues/172)
- Removed duplicate `_core.py`; `build_transition_matrices` accepts pre-computed counts to avoid redundant computation [#83](https://github.com/ie3-institute/simonaMarkovLoad/issues/83)
- Tracked sample file `dummy.csv` is no longer silently included in the training data [#127](https://github.com/ie3-institute/simonaMarkovLoad/issues/127)

### Changed
- Compute instantaneous kW from cumulative kWh via 15-minute differencing [#1](https://github.com/ie3-institute/simonaMarkovLoad/issues/1)
- Replaced `input.factor` with `input.value_representation` (`cumulative_energy`, `interval_energy`, `power`) and `input.interval_minutes`; the legacy key is rejected with a clear error
- Moved the data root from `data/raw/` to `data/` and removed `data/processed/`; single-model mode accepts loose CSVs or exactly one subdirectory [#127](https://github.com/ie3-institute/simonaMarkovLoad/issues/127)
- Migrated dependency management, packaging, and CI from Poetry to uv [#129](https://github.com/ie3-institute/simonaMarkovLoad/issues/129)
- Each input file is scaled to 1000 kWh/a before the global min/max normalisation. `input.normalization: global` keeps the previous behaviour [#182](https://github.com/ie3-institute/simonaMarkovLoad/issues/182)
- Plots compare one simulated year with the input data instead of showing only the model [#184](https://github.com/ie3-institute/simonaMarkovLoad/issues/184)

[Unreleased]: https://github.com/ie3-institute/simonaMarkovLoad/compare/0.1.1...HEAD
[0.1.1]: https://github.com/ie3-institute/simonaMarkovLoad/compare/0.1.0...0.1.1
[0.1.0]: https://github.com/ie3-institute/simonaMarkovLoad/releases/tag/0.1.0
