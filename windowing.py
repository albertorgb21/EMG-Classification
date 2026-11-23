import numpy as np

def segment_to_windows(df, window_length, trim_start, trim_end):
    """
    Segments a dataframe into fixed-length windows, trimming the start and end.
    
    Parameters:
    - df: pandas DataFrame containing the EMG data with columns ['patient', 'task', ...]
    - window_length: int, number of samples per window
    - trim_start: int, number of samples to trim from the start of each recording
    - trim_end: int, number of samples to trim from the end of each recording
    
    Returns:
    - df_all: pandas DataFrame with an additional 'window' column indicating window labels
    """
    
    df_all = df.copy()
    df_all["window"] = 0  # Initialize window column

    for (patient, task), group in df_all.groupby(["patient", "task"]):
        n_windows = (len(group) - trim_start - trim_end) // window_length
        labels = np.zeros(len(group), dtype=int)
        
        for w in range(n_windows):
            start = trim_start + w * window_length
            labels[start:start + window_length] = w + 1
        
        df_all.loc[group.index, "window"] = labels

    return df_all
