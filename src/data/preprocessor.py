# src/data/preprocessor.py
import re
import json
from sklearn.base import BaseEstimator, TransformerMixin
from config import SLANG_DICT_PATH, PREPROCESS_CONFIG


class TextNormalizer(BaseEstimator, TransformerMixin):
    """
    Custom sklearn Transformer — chuẩn hóa văn bản.

    Kế thừa BaseEstimator + TransformerMixin để:
      - Dùng được trong sklearn Pipeline (pipe.fit / pipe.transform)
      - fit() chỉ chạy trên X_train → không bị data leakage
      - Hỗ trợ get_params() / set_params() cho GridSearchCV sau này
    """

    def __init__(self, cfg=None):
        self.cfg       = cfg or PREPROCESS_CONFIG
        self.slang_map = {}   # Sẽ được load trong fit()

    def fit(self, X, y=None):
        """Load slang dict MỘT LẦN — chỉ trên tập train."""
        if self.cfg.get("apply_slang_map"):
            with open(SLANG_DICT_PATH, "r", encoding="utf-8") as f:
                self.slang_map = json.load(f)
        return self   # ← bắt buộc phải return self

    def transform(self, X, y=None):
        """Áp dụng _normalize() cho từng comment."""
        return [self._normalize(str(text)) for text in X]

    # ── private ───────────────────────────────────────────────────────────
    def _normalize(self, text: str) -> str:
        # 1. Xóa HTML tags: <br>, <b>...</b>, v.v.
        if self.cfg.get("remove_html"):
            text = re.sub(r"<[^>]+>", " ", text)

        # 2. Xóa URLs
        if self.cfg.get("remove_urls"):
            text = re.sub(r"http\S+|www\.\S+", " ", text)

        # 3. Lowercase (phải làm trước khi map slang)
        if self.cfg.get("lowercase"):
            text = text.lower()

        # 4. Map từ lóng → từ chuẩn  (vd: "lol" → "laughing")
        if self.slang_map:
            tokens = text.split()
            tokens = [self.slang_map.get(t, t) for t in tokens]
            text   = " ".join(tokens)

        # 5. Xóa dấu câu & ký tự đặc biệt, giữ lại chữ và số
        if self.cfg.get("remove_punctuation"):
            text = re.sub(r"[^\w\s]", " ", text)

        # 6. Lọc token quá ngắn (vd: "a", "i" nếu min_token_length=2)
        min_len = self.cfg.get("min_token_length", 2)
        tokens  = [t for t in text.split() if len(t) >= min_len]

        return " ".join(tokens)