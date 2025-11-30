import pandas as pd
import pickle
from pathlib import Path
from sklearn.neighbors import NearestNeighbors

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "interactions.csv"
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def build_user_item_matrix(df: pd.DataFrame):
    """
    Rows = users, columns = items, values = ratings.
    Missing ratings are filled with 0.
    """
    user_item = df.pivot_table(
        index="user_id",
        columns="item_id",
        values="rating",
        fill_value=0,
    )
    return user_item


def train_model():
    df = load_data()
    user_item = build_user_item_matrix(df)

    # Simple collaborative filtering via nearest neighbors on user vectors
    knn = NearestNeighbors(metric="cosine", algorithm="brute")
    knn.fit(user_item.values)

    artifact = {
        "knn": knn,
        "user_item": user_item,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)

    print(f"✅ Model trained and saved at {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
