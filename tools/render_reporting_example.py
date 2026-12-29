"""Write a synthetic report and its page images for offline visual review."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers.reporting import comparison, pdf
from tests.test_reporting_pdf import trade_example


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    checkout = Path(__file__).resolve().parents[1]
    if output_dir == checkout or checkout in output_dir.parents:
        parser.error("--output-dir must be outside the repository checkout")
    output_dir.mkdir(parents=True, exist_ok=True)

    import pypdfium2 as pdfium

    report, _, _ = trade_example()
    package = comparison.package(report, [1, 2], [10, 11])
    data = pdf.render(report, [1, 2], [10, 11], package)
    (output_dir / "report.pdf").write_bytes(data)
    document = pdfium.PdfDocument(data)
    measurements = []
    for i, page in enumerate(document):
        rendered = page.render(scale=1.5).to_pil().convert("RGB")
        rendered.save(output_dir / f"page-{i + 1}.png")
        image = np.asarray(rendered)
        text = page.get_textpage()
        boxes = [text.get_charbox(char) for char in range(text.count_chars())]
        bounds = ([min(box[0] for box in boxes), min(box[1] for box in boxes),
                   max(box[2] for box in boxes), max(box[3] for box in boxes)] if boxes else None)
        ink = int((image < 240).any(axis=2).sum())
        height, width, _ = image.shape
        chart_region = None
        if i == 1:
            chart_region = image[int(height * .27):int(height * .75),
                                 int(width * .24):int(width * .61)]
        elif i >= 4:
            chart_region = image[int(height * .20):int(height * .83),
                                 int(width * .55):int(width * .95)]
        measurements.append({
            "page": i + 1,
            "size_pt": [page.get_width(), page.get_height()],
            "characters": text.count_chars(),
            "text_bounds_pt": bounds,
            "ink_pixels": ink,
            "chart_region_ink_pixels": (int((chart_region < 240).any(axis=2).sum())
                                        if chart_region is not None else None),
            "text": text.get_text_range(),
        })
    (output_dir / "measurements.json").write_text(
        json.dumps(measurements, indent=2), encoding="utf-8")
    for item in measurements:
        print(f"Page {item['page']}: {item['size_pt'][0]:.0f}x{item['size_pt'][1]:.0f} pt; "
              f"{item['characters']} characters; {item['ink_pixels']} non-white pixels; "
              f"text bounds {item['text_bounds_pt']}")


if __name__ == "__main__":
    main()
