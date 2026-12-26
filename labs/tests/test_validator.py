import tempfile
import unittest
from pathlib import Path

from labs.validate_public import validate


class ValidatorTests(unittest.TestCase):
    def test_malformed_csv_quoting_and_width(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.csv").write_text('a,b\n"unterminated,b\n')
            self.assertEqual(len(validate(root)), 1)
            (root / "bad.csv").write_text("a,b\n1,2,3\n")
            self.assertEqual(len(validate(root)), 1)

    def test_json_nonfinite_and_relative_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.json").write_text('{"ms":NaN}')
            (root / "README.md").write_text("[missing](lost.md) [external](https://example.com)")
            self.assertEqual(len(validate(root)), 2)
            (root / "bad.json").write_text('{"ms":1.0}')
            (root / "lost.md").write_text("exists")
            self.assertEqual(validate(root), [])
