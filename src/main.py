from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CONFIG
from src.export import export_psdm_json
from src.markov.buckets import assign_buckets, bucket_id
from src.markov.gmm import fit_gmms, sample_value
from src.markov.transition_counts import build_transition_counts
from src.markov.transitions import build_transition_matrices
from src.preprocessing.loader import DATA_DIR, load_timeseries

SIM_DAYS = 365
PER_DAY = 96


def _detect_value_col(df: pd.DataFrame) -> str:
    for c in ["x", "value", "load", "power", "p_norm", "load_norm"]:
        if c in df.columns and np.issubdtype(df[c].dtype, np.number):
            return c
    raise KeyError("numeric load column missing")


def simulate_step(
    probs: np.ndarray, gmms, bucket: int, state: int, rng: np.random.Generator
) -> tuple[int, float]:
    """Robust simulation step that handles missing GMMs."""

    transitions = probs[bucket, state, :].copy()

    valid_states = np.array(
        [gmms[bucket][s] is not None for s in range(len(transitions))]
    )

    if not np.any(valid_states):
        return state, 0.0

    transitions[~valid_states] = 0.0

    if transitions.sum() > 0:
        transitions = transitions / transitions.sum()
    else:

        return state, 0.0

    next_state = rng.choice(len(transitions), p=transitions)

    sampled_value = sample_value(gmms, bucket, next_state, rng=rng)

    return next_state, sampled_value


def _simulate_series(
    probs: np.ndarray,
    gmms,
    start_ts: pd.Timestamp,
    start_state: int,
    periods: int,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng() if rng is None else rng
    ts = pd.date_range(start_ts, periods=periods, freq="15min")
    states = np.empty(periods, dtype=int)
    xs = np.empty(periods, dtype=float)

    s = start_state
    for i, t in enumerate(ts):
        b = bucket_id(t)
        s, x = simulate_step(probs, gmms, b, s, rng)
        states[i] = s
        xs[i] = x

    return pd.DataFrame({"timestamp": ts, "state": states, "x_sim": xs})


def _plot_comparison(
    df: pd.DataFrame,
    sim: pd.DataFrame,
    min_power: float,
    max_power: float,
    title: str,
) -> None:
    # Convert the normalised values back to kW
    real = pd.DataFrame(
        {
            "timestamp": df["timestamp"],
            "source": df["source"],
            "p": min_power + df["power"] * (max_power - min_power),
        }
    )
    sim["p"] = min_power + sim["x_sim"] * (max_power - min_power)

    for data in (real, sim):
        data["hour"] = data["timestamp"].dt.hour + data["timestamp"].dt.minute / 60
        data["weekend"] = data["timestamp"].dt.day_of_week >= 5
        data["month"] = data["timestamp"].dt.month

    datasets = [(real, "original", "C0"), (sim, "simulated", "C1")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    fig.suptitle(title)

    ax = axes[0, 0]
    for data, label, color in datasets:
        profile = data.pivot_table(index="hour", columns="weekend", values="p")
        for weekend, linestyle, day_type in [
            (False, "-", "weekday"),
            (True, "--", "weekend"),
        ]:
            if weekend in profile:
                ax.plot(
                    profile.index,
                    profile[weekend],
                    color=color,
                    linestyle=linestyle,
                    label=f"{label}, {day_type}",
                )
    ax.set_title("Mean daily profile")
    ax.set_xlabel("hour of day")

    ax = axes[0, 1]
    for data, label, color in datasets:
        monthly = data.groupby("month")["p"].mean()
        ax.plot(monthly.index, monthly, marker="o", color=color, label=label)
    ax.set_title("Mean power per month")
    ax.set_xlabel("month")
    ax.set_xticks(range(1, 13))

    ax = axes[1, 0]
    for data, label, color in datasets:
        values = np.sort(data["p"].to_numpy())[::-1]
        ax.plot(np.linspace(0, 100, len(values)), values, color=color, label=label)
    ax.set_title("Load duration curve")
    ax.set_xlabel("share of time in %")

    # First full week (Monday to Sunday) of the first input file
    ax = axes[1, 1]
    first_file = real[real["source"] == real["source"].iloc[0]]
    first_ts = first_file["timestamp"].iloc[0]
    start = first_ts.normalize() + pd.Timedelta(days=7 - first_ts.day_of_week)
    end = start + pd.Timedelta(days=7)
    for data, label, color in [
        (first_file, "original", "C0"),
        (sim, "simulated", "C1"),
    ]:
        week = (data["timestamp"] >= start) & (data["timestamp"] < end)
        ax.plot(
            data["timestamp"][week], data["p"][week], color=color, label=label, lw=0.8
        )
    ax.set_title(f"First full week of {first_file['source'].iloc[0]}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))

    for ax in axes.flat:
        ax.set_ylabel("power in kW")
        ax.set_ylim(bottom=min(0.0, min_power))
        ax.legend()

    plt.show()


def _discover_pools(data_root: Path) -> tuple[list[Path], int]:
    pools = sorted(path for path in data_root.iterdir() if path.is_dir())
    loose_csv_count = sum(1 for path in data_root.glob("*.csv") if path.is_file())
    return pools, loose_csv_count


def _resolve_single_run_dir(data_root: Path) -> Path:
    subdirectories, loose_csv_count = _discover_pools(data_root)
    if not subdirectories:
        return data_root
    if loose_csv_count == 0 and len(subdirectories) == 1:
        return subdirectories[0]
    raise ValueError(
        f"Data layout in {data_root} contains multiple subdirectories or mixes "
        "loose CSV files with subdirectories. Set input.pools: true to train one "
        "model per folder, or consolidate the CSV files into one place."
    )


def _pool_output_path(base: Path, pool_name: str) -> Path:
    return base.with_name(f"{base.stem}_{pool_name}{base.suffix}")


def _run_pipeline(data_dir: Path | None, out_path: Path) -> None:
    df = load_timeseries(
        data_dir=data_dir,
        normalize=True,
        discretize=True,
    )
    output_config = CONFIG.get("output", {})
    gmm_config = CONFIG.get("gmm", {})
    show_plots = bool(output_config.get("show_plots", True))
    power_stats = df.attrs.get("power_stats", {})
    max_power = power_stats.get("max")
    min_power = power_stats.get("min")
    if "bucket" not in df.columns:
        df = assign_buckets(df)

    val_col = _detect_value_col(df)

    counts = build_transition_counts(df)
    probs = build_transition_matrices(df, counts=counts)

    gm_kwargs = {
        "value_col": val_col,
        "n_jobs": int(gmm_config.get("n_jobs", -1)),
        "random_state": gmm_config.get("random_state", 42),
        "verbose": 1,
        "heartbeat_seconds": 60,
    }

    gmms = fit_gmms(df, **gm_kwargs)

    meta = {"records": len(df)}
    if "dropped_negative_deltas" in df.attrs:
        meta["dropped_negative_deltas"] = int(df.attrs["dropped_negative_deltas"])
    meta["time_range"] = {
        "start": df["timestamp"].min().isoformat(),
        "end": df["timestamp"].max().isoformat(),
    }
    if "source" in CONFIG.get("data", {}):
        meta["source"] = CONFIG["data"]["source"]

    try:
        pretty = bool(output_config.get("pretty_json", False))

        out_path.parent.mkdir(parents=True, exist_ok=True)

        export_psdm_json(
            out_path,
            df,
            probs,
            gmms,
            meta=meta,
            gmm_params=gm_kwargs,
            pretty=pretty,
            max_power_kw=max_power,
            min_power_kw=min_power,
        )
        print(f"[export] PSDM JSON written to {out_path}")
    except Exception as e:
        print(f"[export] FAILED to write PSDM JSON: {e}")

    if show_plots:
        sim = _simulate_series(
            probs,
            gmms,
            start_ts=df["timestamp"].iloc[0].normalize(),
            start_state=int(df["state"].iloc[0]),
            periods=SIM_DAYS * PER_DAY,
        )
        _plot_comparison(df, sim, min_power, max_power, out_path.stem)


def main() -> None:
    input_config = CONFIG.get("input", {})
    output_config = CONFIG.get("output", {})
    out_path = Path(output_config.get("psdm_json", "out/psdm_model.json"))

    if not input_config.get("pools", False):
        _run_pipeline(_resolve_single_run_dir(DATA_DIR), out_path)
        return

    pools, loose_csv_count = _discover_pools(DATA_DIR)
    if not pools:
        raise ValueError(
            f"input.pools is enabled, but no pool subdirectories were found in "
            f"{DATA_DIR}."
        )
    if loose_csv_count:
        print(f"[pools] Ignoring {loose_csv_count} loose CSV files in {DATA_DIR}.")

    for pool_dir in pools:
        _run_pipeline(pool_dir, _pool_output_path(out_path, pool_dir.name))


if __name__ == "__main__":
    main()
