from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
UCI_DATA_PATH = DATA_DIR / "SMSSpamCollection"
SAMPLE_DATA_PATH = DATA_DIR / "sms_sample.tsv"
DEFAULT_DATA_PATH = UCI_DATA_PATH if UCI_DATA_PATH.exists() else SAMPLE_DATA_PATH
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "sms_spam_pipeline"
