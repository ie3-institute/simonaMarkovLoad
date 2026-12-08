# simonaMarkovLoad

Trains Markov chain models for synthetic household load profiles in
[SIMONA](https://github.com/ie3-institute/simona).

A time-inhomogeneous Markov chain decides which load state comes next, and a
Gaussian mixture model (GMM) per time bucket and state gives the actual load
value. The trained model is exported as JSON and read by the
[PowerSystemDataModel](https://github.com/ie3-institute/PowerSystemDataModel)
(PSDM).

## Installation

Requires Python >= 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ie3-institute/simonaMarkovLoad
cd simonaMarkovLoad
uv sync
uv run setup  # installs the pre-commit hooks
```

## Usage

### Input data

Put the CSV files into `data/`, either directly or in one subdirectory. Each
file is one household with a timestamp column and a value column. The column
names and the number of header rows to skip are set in `config.yml`.

Timestamps are expected in local time (Europe/Berlin). Gaps in the data are
skipped when counting transitions. If a missing interval means a load of 0,
the zeros have to be in the input data.

### Configuration

```yaml
input:
  skiprows: 21                  # header rows to skip
  timestamp_col: "Zeitstempel"
  value_col: "Messwert"
  value_representation: "interval_energy"
  interval_minutes: 15
  drop_negative_deltas: true
  pools: false
  normalization: "per_file_energy"

model:
  n_states: 10

gmm:
  n_jobs: -1                    # parallel workers for GMM fitting
  random_state: 42

output:
  psdm_json: "out/psdm_model.json"
  show_plots: true              # false for headless runs
```

- `value_representation`: how the value column is read
  - `cumulative_energy`: meter reading in kWh, power is computed from the
    difference of consecutive readings
  - `interval_energy`: energy per interval in kWh
  - `power`: power in kW, used directly
- `interval_minutes`: length of one interval, used to convert energy to power.
  Currently only `15` works, because the buckets are based on quarter hours.
- `drop_negative_deltas`: drops negative differences between meter readings
  (resets, corrections). Only used for `cumulative_energy`.
- `pools`: if `true`, one model is trained per subdirectory of `data/` and
  written to `out/psdm_model_<folder>.json`. Loose CSV files in `data/` are
  ignored then.
- `normalization`: `per_file_energy` or `global`, see
  [Normalisation](#normalisation).
- `n_states`: has to stay at `10` for now, the state thresholds are fixed.

`constant_loads.yml` is still under development and not used by the pipeline
yet.

### Run

```bash
uv run python -m src.main
```

This loads the data, trains the model and writes it to `out/psdm_model.json`.
With `show_plots: true` it then simulates one year and compares it to the
input data: mean daily profile, mean power per month, load duration curve and
one example week, all in kW.

### Output

The JSON file contains the transition matrices, the GMM parameters and the kW
scale (`min_power`, `max_power`) for de-normalisation. The format is described
in the
[PSDM docs](https://github.com/ie3-institute/PowerSystemDataModel/blob/dev/docs/readthedocs/io/markov.md).
PSDM expects the file name `markov_<key>.json`, a load then uses the model via
the load profile `markov_<key>`.

## How it works

### Normalisation

With `per_file_energy` (default) each file is first scaled to 1000 kWh/a. The
annual energy of a file is extrapolated from its mean power, so gaps don't
lower it. The files should still cover about a full year, otherwise the
seasons are weighted wrong. This way the model learns the shape of the load
and not how much a household consumes. With `global` the files are not scaled.

Afterwards all values are normalised to [0, 1] with the global min and max
over all files. Both values are exported, so PSDM can convert the normalised
values back to kW. With `per_file_energy` they refer to a household with about
1000 kWh/a.

### States

The normalised values are split into 10 states. The thresholds are (k/10)² for
k = 1, ..., 9, so low loads have a finer resolution.

### Buckets

Each 15-minute step belongs to one of 12 months × 2 day types (weekday,
weekend) × 96 quarter hours = 2304 buckets:

```
bucket = month * 192 + is_weekend * 96 + quarter_hour
```

### Markov chain

Each bucket has its own transition matrix between the states. Only
consecutive time steps count as transitions. If a state has no observed
transitions in a bucket, its row uses the distribution of the states reached
in that bucket. Buckets without any data keep a self-loop.

### GMM

For each bucket and state a GMM with 1 to 3 components (chosen by BIC) is
fitted to the normalised values. When sampling, a component is picked by its
weight, then a value is drawn from its Gaussian and clamped to [0, 1].

## Development

```bash
uv run pytest
uv run pre-commit run --all-files  # black, isort, ruff
```

## License

BSD 3-Clause, see [LICENSE](LICENSE).

## Contact

Philipp Schmelter - philipp.schmelter@tu-dortmund.de
