# config.py
from pathlib import Path

# ── ĐƯỜNG DẪN ─────────────────────────────────────────────────────────────
BASE_DIR             = Path(__file__).resolve().parent
RAW_DATA_PATH        = BASE_DIR / "data" / "raw" / "YoutubeCommentsDataset.csv"
PROCESSED_TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.csv"
PROCESSED_TEST_PATH  = BASE_DIR / "data" / "processed" / "test.csv"
SLANG_DICT_PATH      = BASE_DIR / "src"  / "utils" / "slang_dict.json"
FIG_DIR              = BASE_DIR / "outputs" / "figures"
REPORT_DIR           = BASE_DIR / "outputs" / "reports"

# ── CẤU HÌNH DỮ LIỆU ──────────────────────────────────────────────────────
DATA_CONFIG = {
    "text_column"    : "Comment",
    "label_column"   : "Sentiment",
    # 3 nhãn hợp lệ — viết thường vì sẽ lowercase khi validate
    "valid_labels"   : ["positive", "negative", "neutral"],
    "test_size"      : 0.2,
    "random_state"   : 42,
}

# ── TIỀN XỬ LÝ ────────────────────────────────────────────────────────────
PREPROCESS_CONFIG = {
    "lowercase"         : True,
    "remove_urls"       : True,
    "remove_html"       : True,
    "remove_punctuation": True,
    "apply_slang_map"   : True,
    "min_token_length"  : 2,
}

# ── TF-IDF ────────────────────────────────────────────────────────────────
TFIDF_CONFIG = {
    "max_features" : 50_000,
    "ngram_range"  : (1, 2),   # unigram + bigram
    "sublinear_tf" : True,     # log(TF) giúp cả NB lẫn LR
    "min_df"       : 2,
    "max_df"       : 0.95,
}

# ── MÔ HÌNH ───────────────────────────────────────────────────────────────
MODEL_CONFIG = {
    "naive_bayes": {
        "alpha": 1.0,
    },
    "logistic_regression": {
        "C"            : 1.0,
        "max_iter"     : 1000,
        "solver"       : "lbfgs",        # hỗ trợ multiclass tốt
        "multi_class"  : "multinomial",  # rõ ràng chọn softmax cho 3 lớp
        "class_weight" : "balanced",     # tự cân bằng cả 3 nhãn
        "random_state" : 42,
        "n_jobs"       : -1,
    },
}

# ── ĐÁNH GIÁ ──────────────────────────────────────────────────────────────
EVAL_CONFIG = {
    "average"        : "macro",   # macro = trung bình đều 3 lớp, không theo tỉ lệ
    "figure_dpi"     : 150,
    "colormap"       : "Blues",
    "report_filename": "comparison_report.csv",
    "cm_filename"    : "confusion_matrices.png",
}