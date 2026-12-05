from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from interview_prep_agent.retriever import EmptyExtractionError, load_text


def write_pdf(path: Path, text: str | None) -> None:
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    if text:
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 150 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as f:
        writer.write(f)


def test_markdown_reads_as_text(tmp_path: Path) -> None:
    p = tmp_path / "n.md"
    p.write_text("# Title\nbody")
    assert load_text(p) == "# Title\nbody"


def test_pdf_goes_through_pdf_reader(tmp_path: Path) -> None:
    p = tmp_path / "n.pdf"
    write_pdf(p, "Kubernetes pods are the smallest deployable unit")
    assert "Kubernetes pods" in load_text(p)


def test_empty_pdf_raises(tmp_path: Path) -> None:
    p = tmp_path / "scan.pdf"
    write_pdf(p, None)
    with pytest.raises(EmptyExtractionError, match="no extractable text"):
        load_text(p)
