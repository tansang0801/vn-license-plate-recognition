import tempfile
import unittest
from pathlib import Path

from scripts.calculate_sha256 import sha256_file


class SHA256Tests(unittest.TestCase):
    def test_known_abc_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "abc.txt"
            path.write_bytes(b"abc")
            self.assertEqual(
                sha256_file(path),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )


if __name__ == "__main__":
    unittest.main()
