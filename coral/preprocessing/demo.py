"""Generate a synthetic three-sheet workbook and validate its processing path."""
import argparse
from pathlib import Path
from test_preprocess import three_sheet_rows, prepare_three_sheet

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    dest = parser.parse_args().destination
    dest.mkdir(parents=True, exist_ok=False)
    print(prepare_three_sheet(dest, three_sheet_rows()))
