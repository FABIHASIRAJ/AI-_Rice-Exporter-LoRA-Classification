
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "rice_exporter_dataset_1000.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "splits"

RANDOM_SEED = 42

def main():
    print("Loading rice exporter dataset...")

    if not DATA_FILE.exists():
        print(f"ERROR: Dataset not found: {DATA_FILE}")
        print("Check that the CSV file is inside the data folder.")
        return

    df = pd.read_csv(DATA_FILE)

    # Check required columns
    required_columns = {"text", "label"}
    if not required_columns.issubset(df.columns):
        print("ERROR: CSV must contain 'text' and 'label' columns.")
        print("Columns found:", list(df.columns))
        return

    print("\n--- Dataset Validation ---")
    print("Total rows:", len(df))
    print("Unique messages:", df["text"].nunique())
    print("Missing values:\n", df[["text", "label"]].isna().sum())
    print("\nCategory counts:\n", df["label"].value_counts())

    # Stop if the data has missing or duplicate records
    if df[["text", "label"]].isna().any().any():
        print("\nERROR: Missing text or labels found. Fix them first.")
        return

    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()

    if (df["text"] == "").any() or (df["label"] == "").any():
        print("\nERROR: Empty text or label found.")
        return

    if df["text"].duplicated().any():
        print("\nERROR: Duplicate messages found. Review them first.")
        return

    if df["label"].nunique() != 5:
        print("\nERROR: Expected exactly 5 categories.")
        return

    # 70% training, 15% validation, 15% testing
    train_df, remaining_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=df["label"]
    )

    val_df, test_df = train_test_split(
        remaining_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=remaining_df["label"]
    )

    # Save the three separate datasets
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        OUTPUT_DIR / "train.csv", index=False, encoding="utf-8-sig"
    )
    val_df.to_csv(
        OUTPUT_DIR / "validation.csv", index=False, encoding="utf-8-sig"
    )
    test_df.to_csv(
        OUTPUT_DIR / "test.csv", index=False, encoding="utf-8-sig"
    )

    print("\n--- Split Results ---")
    print(f"Training:   {len(train_df)} rows ({len(train_df)/len(df):.0%})")
    print(f"Validation: {len(val_df)} rows ({len(val_df)/len(df):.0%})")
    print(f"Testing:    {len(test_df)} rows ({len(test_df)/len(df):.0%})")

    print("\n--- Category Balance ---")
    for name, part in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Testing", test_df),
    ]:
        print(f"\n{name}:\n{part['label'].value_counts().sort_index()}")

    # Confirm that messages do not overlap between splits
    train_text = set(train_df["text"])
    val_text = set(val_df["text"])
    test_text = set(test_df["text"])

    assert train_text.isdisjoint(val_text)
    assert train_text.isdisjoint(test_text)
    assert val_text.isdisjoint(test_text)

    print("\nSUCCESS: Dataset checked and split files saved.")
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
