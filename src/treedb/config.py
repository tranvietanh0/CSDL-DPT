"""Cấu hình dùng chung cho toàn bộ hệ thống."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "_cache"
IMG_DIR = DATA_DIR / "images"          # Ảnh đã chuẩn hóa 512 × 512 còn nền, dùng làm đầu vào để tách nền.
NOBG_DIR = DATA_DIR / "images_nobg"    # Ảnh cây đã tách nền trắng được CSDL tham chiếu.
RAW_MANIFEST = DATA_DIR / "raw_manifest.csv"
MANIFEST = DATA_DIR / "manifest.csv"
QUERY_DIR = DATA_DIR / "queries"
QUERY_MANIFEST = DATA_DIR / "queries.csv"
MANUAL_EXCLUDE = DATA_DIR / "manual_exclude.csv"
DB_PATH = ROOT / "db" / "tree_features.sqlite"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "docs" / "figures"

# Kích thước ảnh vuông sau khi chuẩn hóa.
IMAGE_SIZE = 512
JPEG_QUALITY = 92

# Số ảnh tối thiểu theo đề bài.
MIN_IMAGES = 500
# Số ảnh có nhãn giữ riêng để truy vấn thử.
HOLDOUT_QUERIES = 10

# Trọng số mặc định của các bộ đặc trưng có tổng bằng 1.
DEFAULT_WEIGHTS = {"color": 0.30, "shape": 0.25, "texture": 0.20, "deep": 0.25}

# Độ đo khoảng cách mặc định cho từng bộ.
SET_METRIC = {"color": "l1", "shape": "l2", "texture": "l2", "deep": "cosine"}

TOP_K = 5
KMEANS_K = 8
KMEANS_MIN_CLUSTERS = 2   # Số cụm gần nhất tối thiểu được xét khi truy vấn K-means.
KDTREE_PCA_DIM = 32
RTREE_PCA_DIM = 8     # Cây R dùng 8 thành phần chính đầu tiên để giới hạn số chiều của hộp bao.
CANDIDATE_POOL = 60  # Kích thước tập ứng viên trước khi xếp hạng lại.

USER_AGENT = "TreeCBIR/1.0 (student project PTIT; contact manhnd@the1studio.org)"
