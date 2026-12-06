"""Konfigurasi path, metadata fitur, dan konstanta sistem."""

from pathlib import Path
from typing import TypedDict


class FeatureMeta(TypedDict):
    """Metadata tampilan dan validasi untuk satu fitur numerik."""

    label: str
    short_label: str
    description: str
    step: float
    min_physical: float | None
    max_physical: float | None


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
MODELS_DIR: Path = PROJECT_ROOT / "models"

PREFERRED_DATASET_FILENAME: str = "Crop_recommendation.csv"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.joblib"
EVALUATION_RESULTS_PATH: Path = MODELS_DIR / "evaluation_results.json"

DEFAULT_TARGET_COLUMN: str = "label"
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5

# Catatan penting: satuan N, P, K tidak dicantumkan pada dataset CSV asli,
# sehingga tidak ditambahkan satuan fiktif agar sesuai spesifikasi data.
FEATURE_METADATA: dict[str, FeatureMeta] = {
    "N": {
        "label": "Nitrogen (N)",
        "short_label": "Nitrogen (N)",
        "description": "Kandungan nitrogen tanah sesuai skala nilai pada dataset (satuan tidak dijelaskan di CSV).",
        "step": 1.0,
        "min_physical": 0.0,
        "max_physical": None,
    },
    "P": {
        "label": "Fosfor (P)",
        "short_label": "Fosfor (P)",
        "description": "Kandungan fosfor tanah sesuai skala nilai pada dataset (satuan tidak dijelaskan di CSV).",
        "step": 1.0,
        "min_physical": 0.0,
        "max_physical": None,
    },
    "K": {
        "label": "Kalium (K)",
        "short_label": "Kalium (K)",
        "description": "Kandungan kalium tanah sesuai skala nilai pada dataset (satuan tidak dijelaskan di CSV).",
        "step": 1.0,
        "min_physical": 0.0,
        "max_physical": None,
    },
    "temperature": {
        "label": "Suhu (°C)",
        "short_label": "Suhu (°C)",
        "description": "Suhu lingkungan dalam derajat Celsius (°C).",
        "step": 0.5,
        "min_physical": -50.0,
        "max_physical": 70.0,
    },
    "humidity": {
        "label": "Kelembapan (%)",
        "short_label": "Kelembapan (%)",
        "description": "Kelembapan relatif udara dalam persen (%).",
        "step": 0.5,
        "min_physical": 0.0,
        "max_physical": 100.0,
    },
    "ph": {
        "label": "pH Tanah",
        "short_label": "pH Tanah",
        "description": "Tingkat keasaman atau kebasaan tanah pada skala pH (0–14).",
        "step": 0.1,
        "min_physical": 0.0,
        "max_physical": 14.0,
    },
    "rainfall": {
        "label": "Curah Hujan (mm)",
        "short_label": "Curah Hujan (mm)",
        "description": "Nilai curah hujan pada dataset (umumnya dalam milimeter/mm).",
        "step": 1.0,
        "min_physical": 0.0,
        "max_physical": None,
    },
}

CROP_INDONESIAN_LABELS: dict[str, str] = {
    "apple": "Apel",
    "banana": "Pisang",
    "blackgram": "Kacang Urad (Black Gram)",
    "chickpea": "Kacang Arab (Chickpea)",
    "coconut": "Kelapa",
    "coffee": "Kopi",
    "cotton": "Kapas",
    "grapes": "Anggur",
    "jute": "Yute / Rami",
    "kidneybeans": "Kacang Merah (Kidney Beans)",
    "lentil": "Lentil",
    "maize": "Jagung",
    "mango": "Mangga",
    "mothbeans": "Kacang Ngengat (Moth Beans)",
    "mungbean": "Kacang Hijau",
    "muskmelon": "Melon (Muskmelon)",
    "orange": "Jeruk",
    "papaya": "Pepaya",
    "pigeonpeas": "Kacang Gude (Pigeon Peas)",
    "pomegranate": "Delima",
    "rice": "Padi / Beras",
    "watermelon": "Semangka",
}


def get_feature_label(column_name: str) -> str:
    """Mengembalikan label fitur berbahasa Indonesia yang ramah pengguna."""
    meta = FEATURE_METADATA.get(column_name)
    return meta["label"] if meta else column_name


def get_crop_display_name(raw_label: str) -> str:
    """Menampilkan nama label aktual dataset disertai padanan bahasa Indonesia jika tersedia."""
    indo = CROP_INDONESIAN_LABELS.get(raw_label)
    if indo:
        return f"{raw_label} ({indo})"
    return raw_label
