import argparse
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

DATASET_URL = (
    "https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset/"
    "releases/download/v1.2.1/HIT-UAV.zip"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "HIT-UAV.zip"
CHUNK_SIZE = 1024 * 1024  # 1 MB


def download_file(url: str, dest: Path) -> None:
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=30) as response:
        content_length = response.headers.get("Content-Length")
        total_size = int(content_length) if content_length is not None else None

        with (
            tmp_path.open("wb") as f,
            tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest.name,
            ) as pbar,
        ):
            while chunk := response.read(CHUNK_SIZE):
                f.write(chunk)
                pbar.update(len(chunk))

    tmp_path.replace(dest)


def extract_zip(archive_path: Path, extract_to: Path) -> None:
    with zipfile.ZipFile(archive_path, "r") as zf:
        print(f"Extracting {len(zf.namelist())} files to {extract_to}...")
        zf.extractall(extract_to)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download HIT-UAV dataset.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and overwrite existing data.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded ZIP archive after extraction.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    has_data = any(p.suffix not in {".part", ".zip"} for p in RAW_DIR.iterdir())
    if has_data and not args.force:
        print(f"Dataset already exists in {RAW_DIR}. Use --force to overwrite.")
        return

    download_file(DATASET_URL, ZIP_PATH)
    extract_zip(ZIP_PATH, RAW_DIR)

    if not args.keep_zip:
        ZIP_PATH.unlink(missing_ok=True)

    print("Done.")


if __name__ == "__main__":
    main()
