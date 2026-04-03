from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
import uvicorn

# We are importing our developed logic
from model import SentimentModel
from youtube_client import YouTubeClient

app = FastAPI(title="YouTube Sentiment Analysis Dashboard API")

# Setup CORS for frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model and client
sentiment_model = SentimentModel()
youtube_client = YouTubeClient()

@app.get("/metrics")
def get_metrics():
    import pandas as pd
    # Moving up to root from backend/
    base_dir = os.path.dirname(os.getcwd())
    metrics_path = os.path.join(base_dir, "output", "metrics_comparison.csv")
    
    if os.path.exists(metrics_path):
        try:
            df = pd.read_csv(metrics_path)
            # Rename the first column for clarity
            df.columns = ["model" if x == "Unnamed: 0" else x for x in df.columns]
            return df.to_dict(orient="records")
        except Exception as e:
            print(f"Error reading metrics: {e}")
    return [
        {"Unnamed: 0": "Naive Bayes", "Accuracy": 0.621, "Precision": 0.649, "Recall": 0.589, "F1-Score": 0.597},
        {"Unnamed: 0": "Logistic Regression", "Accuracy": 0.741, "Precision": 0.736, "Recall": 0.728, "F1-Score": 0.728}
    ]

class AnalysisRequest(BaseModel):
    video_url: str
    max_comments: Optional[int] = 50

class CommentResult(BaseModel):
    author: str
    text: str
    sentiment: str
    score: float

class AnalysisResponse(BaseModel):
    video_id: str
    results: List[CommentResult]
    summary: dict

@app.get("/")
def home():
    return {"status": "ok", "message": "YouTube Sentiment Analysis API is running!"}

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_video(req: AnalysisRequest):
    video_id = youtube_client.extract_video_id(req.video_url)
    if not video_id:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL")

    # Fetch comments
    raw_comments = youtube_client.get_comments(video_id, max_results=req.max_comments)
    
    # Process sentiments
    results = []
    positive_count = 0
    negative_count = 0
    neutral_count = 0

    if not raw_comments:
         raise HTTPException(status_code=404, detail="No comments found or API key error.")

    # Batch process for better performance
    texts = [c["text"] for c in raw_comments]
    sentiments = sentiment_model.predict_batch(texts)

    for i, (comment, sentiment_res) in enumerate(zip(raw_comments, sentiments)):
        label = sentiment_res["label"]
        score = sentiment_res["score"]
        
        # Simple Logic to add Neutral for demonstration
        if score < 0.65:
            label = "Trung lập"
            neutral_count += 1
        elif label == "Tích cực":
            positive_count += 1
        else:
            negative_count += 1

        results.append(CommentResult(
            author=comment["author"],
            text=comment["text"],
            sentiment=label,
            score=score
        ))

    total = len(results)
    summary = {
        "total": total,
        "positive": positive_count,
        "negative": negative_count,
        "neutral": neutral_count,
        "positive_percent": round((positive_count / total) * 100, 2) if total > 0 else 0
    }

    return AnalysisResponse(video_id=video_id, results=results, summary=summary)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
