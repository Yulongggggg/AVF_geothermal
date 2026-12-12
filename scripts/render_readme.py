"""Export the seven standalone GeoUNO figure PDFs as full-page PNGs."""

import argparse
from pathlib import Path

import pymupdf

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "images"
FIGURES = ("Fig1", "Fig2", "Fig3", "Fig4", "Fig5", "Fig6", "CO2")


def export_figures(source: Path, output: Path, width: int = 3600) -> None:
    """Render at the requested pixel width without cropping or drawing annotations."""
    if width <= 0:
        raise ValueError("Image width must be positive")
    files = [source / f"{name}.pdf" for name in FIGURES]
    missing = [pdf.name for pdf in files if not pdf.is_file()]
    if missing:
        raise FileNotFoundError("Missing figure PDFs: " + ", ".join(missing))

    # Reject multi-page documents before replacing any existing images.
    for pdf in files:
        with pymupdf.open(pdf) as doc:
            if not doc.is_pdf or doc.needs_pass or len(doc) != 1:
                raise ValueError(f"Expected one unencrypted PDF page in {pdf.name}")

    output.mkdir(parents=True, exist_ok=True)
    for pdf in files:
        with pymupdf.open(pdf) as doc:
            page = doc[0]
            scale = width / page.rect.width
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False, annots=False
            )
            dpi = round(72 * scale)
            pix.set_dpi(dpi, dpi)
            target = output / f"{pdf.stem.lower()}.png"
            target.write_bytes(pix.tobytes("png"))
            print(f"{pdf.name} -> {target.name} ({pix.width} x {pix.height})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf_dir", type=Path, help="Directory containing Fig1.pdf through Fig6.pdf and CO2.pdf")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="PNG destination (default docs/images)")
    parser.add_argument("--width", type=int, default=3600, help="Width in pixels (default 3600)")
    args = parser.parse_args()
    export_figures(args.pdf_dir, args.output_dir, args.width)


if __name__ == "__main__":
    main()
