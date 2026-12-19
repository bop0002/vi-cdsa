from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
VNCORENLP_DIR = ROOT / "models" / "vncorenlp"

SEED = 42
MIN_WORDS = 3
LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
# foody_ds gốc: 0 = negative, 1 = positive, 2 = neutral (đã kiểm chứng bằng tỷ lệ từ khen/chê)
FOODY_DS_LABEL_MAP = {0: 0, 1: 2, 2: 1}

OUTPUT_COLUMNS = [
    "id", "domain", "source", "rating", "label", "label_source", "split",
    "text_raw", "text_clean", "text_ml", "text_dl", "n_words",
]
# foody_ds is a labelled Foody dataset, so the output names both B sources "foody" (group_id stays internal, for the split)
OUTPUT_SOURCE = {"foody_ds": "foody"}
