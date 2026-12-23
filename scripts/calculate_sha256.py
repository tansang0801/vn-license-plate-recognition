"""Tính SHA-256 của một file, đọc từng khối 1 MiB."""

import argparse
import hashlib
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Đường dẫn file cần tính SHA-256")
    args = parser.parse_args()
    try:
        print(sha256_file(args.file))
    except OSError as exc:
        parser.error(f"Không đọc được file: {exc}")


if __name__ == "__main__":
    main()
