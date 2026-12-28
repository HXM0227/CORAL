"""Check workbook schema handling using synthetic operating data."""
import tempfile
from pathlib import Path
import unittest

import pandas as pd
from input_aliases import LABELS
import preprocess
from test_preprocess import settings, three_sheet_rows, write_three_sheet_workbook


class InputAliases(unittest.TestCase):
    def test_workbook_equivalence(self):
        reverse = {label: source for source, label in LABELS.items()}
        tables = three_sheet_rows()
        localized = {
            reverse[sheet]: [
                {reverse.get(field, field): value for field, value in row.items()}
                for row in rows
            ]
            for sheet, rows in tables.items()
        }
        with tempfile.TemporaryDirectory() as folder:
            frames = []
            for label, data in (("english", tables), ("localized", localized)):
                path = Path(folder) / (label + ".xlsx")
                write_three_sheet_workbook(path, data)
                frame, _, _ = preprocess.read_vehicle_table(path, preprocess.default_protocol(), settings())
                frames.append(frame)
            pd.testing.assert_frame_equal(*frames)

    def test_ambiguous_columns(self):
        source = next(key for key, value in LABELS.items() if value == "timestamp")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ambiguous.csv"
            path.write_text(f"timestamp,{source}\n1,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate columns"):
                preprocess.read_vehicle_table(path, preprocess.default_protocol(), settings())
