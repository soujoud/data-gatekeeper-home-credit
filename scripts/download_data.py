import subprocess
from pathlib import Path


def download_home_credit() -> None:
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "kaggle",
            "competitions",
            "download",
            "-c",
            "home-credit-default-risk",
            "-p",
            str(raw_dir),
        ],
        check=True,
    )


if __name__ == "__main__":
    download_home_credit()
