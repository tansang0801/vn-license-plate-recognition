"""Small CPU-only utilities shared by the OCR character notebook bundle."""
from pathlib import Path, PurePosixPath, PureWindowsPath
import hashlib
import json
import os
import tempfile

ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ"
VERSION = "ocr-char/1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, obj):
    """Publish complete UTF-8 JSON atomically within the target filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(obj, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def safe_path(root, relative):
    """Resolve a portable relative path, rejecting traversal and escaping links."""
    root = Path(root).resolve()
    relative = str(relative)
    pure = PurePosixPath(relative)
    require(bool(relative) and relative != "." and "\\" not in relative
            and not pure.is_absolute() and not PureWindowsPath(relative).drive
            and ".." not in pure.parts and ":" not in relative and "\x00" not in relative,
            f"Unsafe relative path: {relative!r}")
    result = root.joinpath(*pure.parts).resolve()
    require(result.is_relative_to(root) and result != root,
            f"Unsafe path escapes dataset root: {relative!r}")
    return result
