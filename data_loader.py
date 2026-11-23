# Since the name and folder of the files are important to keep signals organized, it is important to add 3 columns to the DF
# The first column will be the patient (sub, sub1, sub2, sub3 and sub4 will be ID1, ID2, ID3, ID4 and ID5 respectively)
# The second column will correspond to the task: Elbowing, Frontkicking, Hamering, Headering, Kneeing, Pulling, Punching, Pushing, Sidekicking,
# Slapping, Bowing, Clapping, Handshaking, Hugging, Jumping, Running, Seating, Standing, Walking and Waving. The first 10 tasks
# will be labeled as aggresive and the last 10 as normal in a 3rd new column.
#
# Two folder layouts exist:
#   sub/Aggressive|Normal/task.csv
#   sub1..sub4/Aggressive|Normal/txt/task.txt   (the log folder has the Delsys formatted files, not used)

import numpy as np
import pandas as pd
from pathlib import Path

def load_emg_dataset():
    dataset_dir = Path(r"..\EMGClassificationDataset")

    subject_ids = {
        "sub": "ID1",
        "sub1": "ID2",
        "sub2": "ID3",
        "sub3": "ID4",
        "sub4": "ID5",
    }

    aggressive_tasks = [
        "Elbowing", "Frontkicking", "Hamering", "Headering", "Kneeing",
        "Pulling", "Punching", "Pushing", "Sidekicking", "Slapping",
    ]
    normal_tasks = [
        "Bowing", "Clapping", "Handshaking", "Hugging", "Jumping",
        "Running", "Seating", "Standing", "Walking", "Waving",
    ]

    channel_names = ["R-Bic", "R-Tri", "L-Bic", "L-Tri", "R-Thi", "R-Ham", "L-Thi", "L-Ham"]

    # Expected class of each task, and the official spelling of each task name
    task_class = {task.casefold(): "Aggressive" for task in aggressive_tasks}
    task_class.update({task.casefold(): "Normal" for task in normal_tasks})
    task_name = {task.casefold(): task for task in aggressive_tasks + normal_tasks}

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_dir.resolve()}")

    # Function that reads one recording (csv or txt) and returns a dataframe with the 8 channels
    def read_emg(path):
        df = pd.read_csv(path, sep=None, engine="python", header=None)     # delimiter is detected, no header assumed
        df = df.iloc[:, :8]                                                # keep only the first 8 columns, discard anything after (e.g. "label")
        df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")    # drops a text header row if there is one
        if (df.iloc[0].values == np.arange(8)).all():                      # header made of column numbers (0, 1, ..., 7)
            df = df.iloc[1:]
        if df.shape[1] != 8:
            raise ValueError(f"{path}: expected 8 channels, found {df.shape[1]}")
        df.columns = channel_names
        return df.reset_index(drop=True)

    dataframes = []

    for subject_folder, patient_id in subject_ids.items():
        for class_name in ("Aggressive", "Normal"):
            class_folder = dataset_dir / subject_folder / class_name

            # Both layouts: csv files directly in the folder, or txt files inside the txt folder
            files = sorted(class_folder.glob("*.csv")) + sorted((class_folder / "txt").glob("*.txt"))

            for path in files:
                key = path.stem.casefold()
                file_df = read_emg(path)
                file_df["patient"] = patient_id
                file_df["task"] = task_name[key]
                file_df["class"] = class_name
                dataframes.append(file_df)

    df_all = pd.concat(dataframes, ignore_index=True)

    print(f"Loaded {len(dataframes)} files")
    print(df_all.shape)
    print(df_all.groupby("patient")["task"].nunique())      # expected: 20 tasks per patient

    return df_all