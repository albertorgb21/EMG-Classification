from data_loader import load_emg_dataset
from windowing import segment_to_windows
from make_embeddings import make_embeddings


def main():
    df_raw = load_emg_dataset()

    df = segment_to_windows(
        df_raw,
        window_length=800,
        trim_start=300,
        trim_end=200,
    )

    embeddings = make_embeddings(df)
    embeddings.to_csv("embeddings.csv", index=False)

    print(f"Created {len(embeddings)} rows and {len(embeddings.columns)} columns.")
    return embeddings


if __name__ == "__main__":
    embeddings = main()