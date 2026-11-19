import tempfile
import unittest
from pathlib import Path

from cryptography.fernet import Fernet

from rsi.planning import apply
from rsi.storage import Journal, seal, unseal


class Core(unittest.TestCase):
    def test_eval_path(self):
        with self.assertRaisesRegex(ValueError, "Forbidden"):
            apply({"changes": [{"path": "eval/script", "from": 1, "to": 2}]}, {"lr": 1}, {"lr": [0, 2]})

    def test_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "score"
            key = Fernet.generate_key()
            scores = [0.123456789]
            commitment = seal(p, key, scores)
            self.assertNotIn(b"0.123456789", p.read_bytes())
            self.assertEqual(unseal(p, key, commitment)["scores"], scores)
            with self.assertRaises(ValueError):
                unseal(p, key, "0" * 64)
            p.write_bytes(p.read_bytes()[:-10])
            with self.assertRaises(ValueError):
                unseal(p, key, commitment)

    def test_torn_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            j = Journal(p)
            j.append(0, "start", "N0")
            with j.path.open("ab") as stream:
                stream.write(b'{"half"')
            Journal(p, repair=True).append(1, "end", "N1")
            self.assertEqual(len(Journal(p).events), 2)
