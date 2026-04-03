import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
import nltk
import webbrowser
import http.server
import socketserver
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import warnings

# --- CONFIGURATION ---
warnings.filterwarnings('ignore')
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
OUTPUT_DIR = "output"
CSV_PATH = "YT_Videos_Comments.csv"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Ensure NLTK data is present
print("Khởi tạo tài nguyên NLTK...")
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
except Exception as e:
    print(f"NLTK Warning: {e}")

# ==========================================
# STEP 1: DATA LOADING & LABELING
# ==========================================
def load_and_label_data(max_samples=10000):
    if os.path.exists(CSV_PATH):
        print(f"Đang tải dữ liệu thực từ {CSV_PATH} (lấy mẫu {max_samples} dòng)...")
        try:
            df = pd.read_csv(CSV_PATH, usecols=['Comment (Actual)', 'Video Title'], nrows=max_samples*2)
            df = df.dropna(subset=['Comment (Actual)']).head(max_samples)
            
            print("Đang tự động gắn nhãn cảm xúc bằng VADER...")
            sid = SentimentIntensityAnalyzer()
            
            def get_vader_label(text):
                score = sid.polarity_scores(str(text))['compound']
                if score >= 0.05: return 'Tích cực'
                elif score <= -0.05: return 'Tiêu cực'
                else: return 'Trung lập'
            
            df['sentiment'] = df['Comment (Actual)'].apply(get_vader_label)
            df = df.rename(columns={'Comment (Actual)': 'comment'})
            print(f"Đã tải thành công: {len(df)} mẫu.")
            return df
        except Exception as e:
            print(f"Lỗi đọc CSV: {e}. Đang chuyển sang dữ liệu mô phỏng.")
    
    return generate_simulated_data(n_samples=600)

def generate_simulated_data(n_samples=600):
    np.random.seed(42)
    sentiments = ['Tích cực', 'Tiêu cực', 'Trung lập']
    templates = {
        'Tích cực': ["Amazing video!", "Masterpiece!", "So helpful!"],
        'Tiêu cực': ["Worst video ever.", "Terrible quality.", "Boring."],
        'Trung lập': ["First comment!", "What camera?", "Interesting."]
    }
    data = []
    for sentiment in sentiments:
        for _ in range(n_samples // 3):
            text = np.random.choice(templates[sentiment])
            data.append({'comment': text, 'sentiment': sentiment})
    return pd.DataFrame(data).sample(frac=1).reset_index(drop=True)

df = load_and_label_data()
df.to_csv(os.path.join(OUTPUT_DIR, "processed_data.csv"), index=False)

# ==========================================
# STEP 2: PREPROCESSING
# ==========================================
print("Bước 2: Xử lý tiền dữ liệu văn bản...")
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

df['clean_comment'] = df['comment'].apply(preprocess_text)

# ==========================================
# STEP 3: MODEL BUILDING
# ==========================================
print("Bước 3: Huấn luyện mô hình AI trên dữ liệu thực...")
X = df['clean_comment']
y = df['sentiment']

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

vectorizer = TfidfVectorizer(max_features=1500, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    results[name] = {
        'model': model, 'y_pred': y_pred, 'y_prob': y_prob,
        'metrics': {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_recall_fscore_support(y_test, y_pred, average='macro')[0],
            'Recall': precision_recall_fscore_support(y_test, y_pred, average='macro')[1],
            'F1-Score': precision_recall_fscore_support(y_test, y_pred, average='macro')[2]
        }
    }

# ==========================================
# STEP 4: VISUALIZATION
# ==========================================
print("Bước 4: Cập nhật các chỉ số và biểu đồ phân tích...")
class_names = ['Tiêu cực', 'Trung lập', 'Tích cực']

# 1. Metrics CSV
metrics_df = pd.DataFrame({name: res['metrics'] for name, res in results.items()}).T
metrics_df.to_csv(os.path.join(OUTPUT_DIR, "metrics_comparison.csv"))

# 2. Class Distribution
dist = df['sentiment'].value_counts()
plt.figure(figsize=(8, 8))
plt.pie(dist, labels=dist.index, autopct='%1.1f%%', colors=['#6366f1', '#10b981', '#f59e0b'], startangle=140)
plt.title("Phân phối nhãn cảm xúc thực tế (VADER)")
plt.savefig(os.path.join(OUTPUT_DIR, "sentiment_distribution.png"))
plt.close()

# 3. Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for i, (name, res) in enumerate(results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], cmap='Purples',
                xticklabels=class_names, yticklabels=class_names)
    axes[i].set_title(f"Ma trận nhầm lẫn: {name}")
    axes[i].set_ylabel('Thực tế')
    axes[i].set_xlabel('Dự đoán')
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"))
plt.close()

# 4. Top Features
model_lr = results['Logistic Regression']['model']
feature_names = np.array(vectorizer.get_feature_names_out())
coefs = model_lr.coef_[2] # Positive
top_indices = np.argsort(coefs)[-20:]
plt.figure(figsize=(10, 8))
plt.barh(feature_names[top_indices], coefs[top_indices], color='indigo')
plt.title("Từ khóa tác động mạnh nhất đến cảm xúc Tích cực")
plt.savefig(os.path.join(OUTPUT_DIR, "top_features.png"))
plt.close()

# 5. ROC Curve
y_test_bin = label_binarize(y_test, classes=class_names)
plt.figure(figsize=(10, 8))
for i, color in zip(range(3), ['crimson', 'royalblue', 'mediumseagreen']):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], results['Logistic Regression']['y_prob'][:, i])
    plt.plot(fpr, tpr, color=color, label=f'{class_names[i]} (AUC = {auc(fpr, tpr):.2f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
plt.title('Phân tích độ nhạy ROC-AUC')
plt.legend()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_auc_curve.png"))
plt.close()

# 6. Learning Curve
train_sizes, train_scores, test_scores = learning_curve(
    model_lr, X_train, y_train, cv=3, n_jobs=1, train_sizes=np.linspace(0.1, 1.0, 5)
)
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', label="Độ chính xác Huấn luyện")
plt.plot(train_sizes, np.mean(test_scores, axis=1), 's-', label="Độ chính xác Kiểm định")
plt.title("Khả năng mở rộng của mô hình (Learning Curve)")
plt.legend()
plt.savefig(os.path.join(OUTPUT_DIR, "learning_curve.png"))
plt.close()

# 7. Metrics Bar Chart
metrics_df.plot(kind='bar', color=['#6366f1', '#10b981', '#f59e0b', '#ef4444'], figsize=(10, 6))
plt.title("Tổng quan các chỉ số hiệu năng (Dữ liệu thực)")
plt.savefig(os.path.join(OUTPUT_DIR, "metrics_chart.png"))
plt.close()

# ==========================================
# STEP 5: AUTOMATIC SERVER START
# ==========================================
print("\n" + "="*50)
print("PHÂN TÍCH HOÀN TẤT!")
print("="*50)

PORT = 8080
Handler = http.server.SimpleHTTPRequestHandler

# Allowing the reuse of the port if it was recently closed
socketserver.TCPServer.allow_reuse_address = True

print(f"Đang khởi tạo Dashboard tại: http://localhost:{PORT}/output/charts/dashboard.html")
webbrowser.open(f"http://localhost:{PORT}/output/charts/dashboard.html")

try:
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        print("Máy chủ đang chạy... Nhấn Ctrl+C để dừng.")
        httpd.serve_forever()
except OSError as e:
    if e.errno == 98 or e.errno == 10048:
        print(f"\n[Lưu ý] Cổng {PORT} đã được sử dụng. Bạn có thể xem kết quả trực tiếp tại trình duyệt.")
    else:
        print(f"\n[Lỗi] Không thể khởi động máy chủ: {e}")
