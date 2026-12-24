"""OMNI samples and provider missing values."""
import pandas as pd
from clio.backfill.providers._contract import sample, samples_frame

# Hourly OMNI2 fill values; Kp is already divided by ten.
# https://omniweb.gsfc.nasa.gov/html/ow_data.html
OMNI_FILL_VALUES = {
    "bt": 999.9, "bx": 999.9, "by": 999.9, "bz": 999.9, "t": 9999999,
    "n": 999.9, "v": 9999, "kp": 9.9, "dst": 99999,
    "ap": 999, "f10_7": 999.9,
}


def omni_samples(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.drop_duplicates('timestamp', keep='last')
    return samples_frame(
        sample(metric, at, None if pd.isna(value) else value,
               flagged=pd.notna(value) and abs(value) == fill)
        for metric, fill in OMNI_FILL_VALUES.items()
        for at, value in zip(frame.timestamp, frame[metric], strict=True)
    )
