import pandas as pd


def load_price_data(csv_path: str) -> pd.DataFrame:
    """Load and prepare daily AAPL price data."""

    df = pd.read_csv(csv_path)

    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    )

    df = (
        df.dropna(subset=["Date"])
        .sort_values("Date")
        .drop_duplicates(subset="Date")
        .set_index("Date")
    )

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required_columns].copy()

    return df


def clean_price_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing price and volume values."""

    df = df.copy()

    price_columns = [
        "Open",
        "High",
        "Low",
        "Close"
    ]

    df[price_columns] = df[price_columns].ffill()
    df["Volume"] = df["Volume"].fillna(0)

    df = df.dropna()

    return df