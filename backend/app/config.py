from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
UPLOADS_DIR = ROOT_DIR / "uploads"
JOBS_DIR = ROOT_DIR / "jobs"

for directory in (ARTIFACTS_DIR, UPLOADS_DIR, JOBS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
