import fitz  # pymupdf
from pathlib import Path


def render_pdf_pages(pdf_path: str, output_dir: str, dpi: int = 150) -> list[dict]:
    """
    Renders each page of a PDF as a PNG image.

    Args:
        pdf_path:   Path to the input PDF file
        output_dir: Directory to save page images
        dpi:        Resolution for rendering (150 is good balance of quality vs size)

    Returns:
        List of dicts, one per page, containing page metadata and image path
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    doc_name = pdf_path.stem  # filename without extension e.g. "apple_10k_2023"
    pages = []

    doc = fitz.open(str(pdf_path))

    for page_num in range(len(doc)):
        page = doc[page_num]

        # fitz default DPI is 72 - scale matrix to get target DPI
        scale = dpi / 72
        mat = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat)

        # Zero-padded filename so files sort correctly: page_0001.png, page_0002.png ...
        image_filename = f"{doc_name}_page_{page_num + 1:04d}.png"
        image_path = output_dir / image_filename
        pix.save(str(image_path))

        pages.append({
            "doc_name": doc_name,
            "page_num": page_num + 1,        # 1-indexed for readability
            "total_pages": len(doc),
            "image_path": str(image_path),
            "pdf_path": str(pdf_path)
        })

    doc.close()

    print(f"[pdf_renderer] {pdf_path.name} -> {len(pages)} page images saved to {output_dir}")
    return pages
