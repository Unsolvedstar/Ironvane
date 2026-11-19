"""Adapters for public run-to-failure data, mapped onto the engine's telemetry/units schema.

NASA C-MAPSS turbofan (Saxena & Goebel, NASA Ames Prognostics Data Repository): engines run to
failure, 21 sensors per cycle. `hours` = operating cycle. Not haul trucks, but real multi-sensor
run-to-failure data, so it tests whether the survival engine itself is sound.
"""
from pathlib import Path
import pandas as pd
from .features import Schema

# Sensors that actually vary / trend in FD001 (the rest are constant or pure noise).
CMAPSS_SENSORS = [f"s{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
CMAPSS = Schema(sensors=CMAPSS_SENSORS, window=30, step=10, min_age=30, penalty=1.0,
                horizon_step=10, horizon_max=100, default_horizon=30, grid_step=5, grid_max=400, tel_span=120)
_COLS = ["unit", "cycle"] + [f"op{i}" for i in (1, 2, 3)] + [f"s{i}" for i in range(1, 22)]


def _read(path):
    return pd.read_csv(path, sep=r"\s+", header=None, names=_COLS)


def load_cmapss(folder, fd="FD001"):
    """Returns (train_tel, train_units, test_tel, test_units, test_true_rul).
    Train engines ran to failure (event=1). Test engines stop early; their true remaining life
    is in RUL_<fd>.txt and is used only for scoring, never for training."""
    folder = Path(folder)

    def frames(df, prefix, event, extra=0):
        df = df.rename(columns={"cycle": "hours"})
        df["unit_id"] = prefix + df.unit.astype(str)
        df["truck_id"] = df["unit_id"]
        df["component"] = "engine"
        tel = df[["unit_id", "truck_id", "component", "hours"] + CMAPSS_SENSORS]
        units = (tel.groupby("unit_id").agg(truck_id=("truck_id", "first"), component=("component", "first"),
                                            duration=("hours", "max")).reset_index())
        units["event"] = event
        return tel, units

    tr_tel, tr_units = frames(_read(folder / f"train_{fd}.txt"), "E", 1)
    te_tel, te_units = frames(_read(folder / f"test_{fd}.txt"), "T", 0)   # still running at cut-off
    rul = pd.read_csv(folder / f"RUL_{fd}.txt", header=None)[0]
    true_rul = pd.Series(rul.values, index=["T" + str(i + 1) for i in range(len(rul))], name="true_rul")
    return tr_tel, tr_units, te_tel, te_units, true_rul
