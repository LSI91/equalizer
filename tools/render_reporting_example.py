"""Write a synthetic report and its page images for offline visual review."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypdfium2 as pdfium

from helpers.reporting import comparison, pdf
from tests.test_reporting_pdf import trade_example


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report, _, _ = trade_example()
    package = comparison.package(report, [1, 2], [10, 11])
    data = pdf.render(report, [1, 2], [10, 11], package)
    (args.output_dir / "report.pdf").write_bytes(data)
    document = pdfium.PdfDocument(data)
    for i, page in enumerate(document):
        page.render(scale=1.5).to_pil().save(args.output_dir / f"page-{i + 1}.png")
        print(f"Page {i + 1}: {page.get_width():.0f}x{page.get_height():.0f} pt; "
              f"{page.get_textpage().count_chars()} characters")


if __name__ == "__main__":
    main()
