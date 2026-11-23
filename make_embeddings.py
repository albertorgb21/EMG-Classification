import pandas as pd

from emg_features import rms, mav, wl, zc, ssc, wamp, mnf, mdf


DEFAULT_CHANNELS = (
    "R-Bic", "R-Tri", "L-Bic", "L-Tri",
    "R-Thi", "R-Ham", "L-Thi", "L-Ham",
)
DEFAULT_FEATURE_FUNCTIONS = {
    "rms": rms,
    "mav": mav,
    "wl": wl,
    "zc": zc,
    "ssc": ssc,
    "wamp": wamp,
    "mnf": mnf,
    "mdf": mdf,
}


def make_embeddings(trial_df, channels=None, feature_functions=None):
    if channels is None:
        channels = DEFAULT_CHANNELS
    if feature_functions is None:
        feature_functions = DEFAULT_FEATURE_FUNCTIONS

    metadata_columns = ["patient", "task", "class", "window"]
    feature_columns = [
        f"{channel}_{feature_name}"
        for channel in channels
        for feature_name in feature_functions
    ]

    rows = []
    valid_windows = trial_df.loc[trial_df["window"] > 0]

    for (patient, task, activity_class, window_number), window_df in (
        valid_windows.groupby(metadata_columns, sort=True)
    ):
        row = {
            "patient": patient,
            "task": task,
            "class": activity_class,
            "window": window_number,
        }

        for channel in channels:
            signal = window_df[channel].reset_index(drop=True)

            for feature_name, feature_function in feature_functions.items():
                row[f"{channel}_{feature_name}"] = feature_function(signal)

        rows.append(row)

    return pd.DataFrame(rows, columns=metadata_columns + feature_columns)