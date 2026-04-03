from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

class SentimentModel:
    def __init__(self):
        # We use DistilBERT, which is faster and lighter than BERT
        # Use a pre-trained model on sentiment analysis (e.g., 'distilbert-base-uncased-finetuned-sst-2-english')
        model_name = "distilbert-base-uncased-finetuned-sst-2-english"
        print(f"Loading BERT model: {model_name}...")
        self.device = 0 if torch.cuda.is_available() else -1
        self.classifier = pipeline("sentiment-analysis", model=model_name, device=self.device)
        print("Model loaded successfully.")

    def predict(self, text):
        if not text.strip():
            return {"label": "NEUTRAL", "score": 0.5}
        
        result = self.classifier(text[:512])[0]
        # Map labels to Vietnamese for the UI
        label_map = {
            "POSITIVE": "Tích cực",
            "NEGATIVE": "Tiêu cực",
        }
        
        # If the score is low, we might consider it Neutral, but this model is binary.
        # For multi-class (Normal, Positive, Negative), a different model might be needed.
        return {
            "label": label_map.get(result['label'], "Trung lập"),
            "score": round(result['score'], 4)
        }

    def predict_batch(self, texts):
        results = self.classifier(texts, truncation=True, padding=True)
        label_map = {"POSITIVE": "Tích cực", "NEGATIVE": "Tiêu cực"}
        return [
            {
                "label": label_map.get(res['label'], "Trung lập"),
                "score": round(res['score'], 4)
            } for res in results
        ]
