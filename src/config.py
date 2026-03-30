from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    data_path: str = os.getenv("DATA_PATH", "train.csv")
    test_path: str = os.getenv("TEST_PATH", "test.csv")
    sample_submission_path: str = os.getenv("SAMPLE_SUBMISSION_PATH", "sample_submission.csv")
    target_col: str = os.getenv("TARGET_COL", "target")
    id_col: str = os.getenv("ID_COL", "_id")

    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "")
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

    hf_token: str = os.getenv("HF_TOKEN", "")

    test_size: float = float(os.getenv("TEST_SIZE", "0.2"))
    random_state: int = int(os.getenv("RANDOM_STATE", "42"))

    artifacts_dir: str = os.getenv("ARTIFACTS_DIR", "artifacts")
    submission_path: str = os.getenv("SUBMISSION_PATH", "submission.csv")
