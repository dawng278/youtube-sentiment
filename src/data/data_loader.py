# src/data/data_loader.py
import pandas as pd
import logging
from sklearn.model_selection import train_test_split
from config import RAW_DATA_PATH, DATA_CONFIG

logger = logging.getLogger(__name__)

def load_raw_data(path=None) -> pd.DataFrame:
    """Đọc CSV gốc, trả về DataFrame thô."""
    path = path or RAW_DATA_PATH
    logger.info(f"Loading: {path}")
    df = pd.read_csv(path, encoding="utf-8")
    logger.info(f"Shape gốc: {df.shape}")
    return df


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Làm sạch dữ liệu:
      1. Bỏ dòng thiếu text hoặc nhãn
      2. Chuẩn hóa nhãn về chữ thường
      3. Chỉ giữ 3 nhãn hợp lệ trong valid_labels
    """
    text_col  = DATA_CONFIG["text_column"]
    label_col = DATA_CONFIG["label_column"]
    valid     = DATA_CONFIG["valid_labels"]   # ["positive","negative","neutral"]

    before = len(df)

    # Bỏ dòng thiếu hoặc text rỗng
    df = df.dropna(subset=[text_col, label_col])
    df = df[df[text_col].str.strip() != ""]

    # Chuẩn hóa nhãn về chữ thường để tránh lỗi "Positive" vs "positive"
    df[label_col] = df[label_col].str.lower().str.strip()

    # Chỉ giữ 3 nhãn hợp lệ
    df = df[df[label_col].isin(valid)].reset_index(drop=True)

    logger.info(f"Validate: {before} → {len(df)} dòng")
    logger.info("Phân bố nhãn:\n" + df[label_col].value_counts().to_string())
    return df


def split_data(df: pd.DataFrame):
    """
    Stratified split → (X_train, X_test, y_train, y_test).
    stratify=y đảm bảo cả 3 nhãn có tỉ lệ đều nhau ở train & test.
    ⚠️  KHÔNG fit transformer nào ở đây!
    """
    X = df[DATA_CONFIG["text_column"]]
    y = df[DATA_CONFIG["label_column"]]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = DATA_CONFIG["test_size"],
        random_state = DATA_CONFIG["random_state"],
        stratify     = y
    )

    # Log để kiểm tra tỉ lệ sau split
    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")
    logger.info("Nhãn train:\n" + y_train.value_counts().to_string())

    return X_train, X_test, y_train, y_test


def get_data():
    """Hàm duy nhất các thành viên khác cần gọi."""
    df = load_raw_data()
    df = validate_data(df)
    return split_data(df)