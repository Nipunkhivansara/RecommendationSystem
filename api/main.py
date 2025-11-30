from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import pickle
import numpy as np
import time

app = FastAPI(title="G-Rec Recommendation Service")

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.pkl"

# Load model at startup
with open(MODEL_PATH, "rb") as f:
    artifact = pickle.load(f)

knn = artifact["knn"]
user_item = artifact["user_item"]

user_ids = list(user_item.index)
item_ids = list(user_item.columns)

user_index_map = {uid: idx for idx, uid in enumerate(user_ids)}
item_index_map = {iid: idx for idx, iid in enumerate(item_ids)}


class RecommendRequest(BaseModel):
    user_id: int
    top_k: int = 5


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/recommendations")
def get_recommendations(req: RecommendRequest):
    start_time = time.time()

    if req.user_id not in user_index_map:
        raise HTTPException(status_code=404, detail="User not found")

    user_idx = user_index_map[req.user_id]
    user_vector = user_item.values[user_idx].reshape(1, -1)

    # find k nearest neighbors (similar users)
    n_neighbors = min(5, len(user_ids))
    distances, indices = knn.kneighbors(user_vector, n_neighbors=n_neighbors)
    similar_users_idx = indices[0]
    distances = distances[0]

    scores = np.zeros(len(item_ids))

    for idx, dist in zip(similar_users_idx, distances):
        # higher weight for closer neighbors
        weight = 1.0 if dist == 0 else 1.0 / dist
        scores += user_item.values[idx] * weight

    # Don't recommend items the user already rated
    user_rated = user_item.values[user_idx] > 0
    scores[user_rated] = -1e9

    top_indices = np.argsort(scores)[::-1][:req.top_k]
    recommendations = [
        int(item_ids[i]) for i in top_indices if scores[i] > -1e8
    ]

    latency_ms = (time.time() - start_time) * 1000.0

    return {
        "user_id": req.user_id,
        "recommendations": recommendations,
        "latency_ms": round(latency_ms, 2),
    }
