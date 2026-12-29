"""Write a synthetic report and its page images for offline visual review."""

import argparse
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypdfium2 as pdfium

from helpers import overlays
from helpers.reporting import pdf, snapshot
from tests.test_equalizer import engine_values, synthetic_market, synthetic_positions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = snapshot.capture(("Synthetic portfolio",), synthetic_positions(), engine_values(),
                              overlays.empty_frame(), synthetic_market(), 1, datetime.now())
    data = pdf.render(report)
    (args.output_dir / "report.pdf").write_bytes(data)
    document = pdfium.PdfDocument(data)
    for i, page in enumerate(document):
        page.render(scale=1.5).to_pil().save(args.output_dir / f"page-{i + 1}.png")
        print(f"Page {i + 1}: {page.get_width():.0f}x{page.get_height():.0f} pt; "
              f"{page.get_textpage().count_chars()} characters")


if __name__ == "__main__":
    main()
