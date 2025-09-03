import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path: str, test_size: float=0.2, seed: int=42):
    df = pd.read_csv(path, engine="python", on_bad_lines="skip", encoding="utf-8")
    df = df.drop(columns=["Unnamed: 0"], errors="ignore").rename(columns={"Email Text": "text", "Email Type": "label"})
    df["label"] = df["label"].map({"Safe Email": 0, "Phishing Email": 1})
    train_idx, test_idx = train_test_split(df.index, test_size=test_size, stratify=df["label"], random_state=seed)
    return df, train_idx, test_idx
