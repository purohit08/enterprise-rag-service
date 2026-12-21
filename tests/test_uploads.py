import pytest

from app.uploads import safe_pdf_name


@pytest.mark.parametrize(
    "given, expected",
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/report.pdf", "report.pdf"),
        ("/tmp/report.PDF", "report.PDF"),
        ("..\\..\\report.pdf", "report.pdf"),
    ],
)
def test_directories_are_dropped(given, expected):
    assert safe_pdf_name(given) == expected


@pytest.mark.parametrize("bad", [None, "", "..", "../", "notes.txt", ".pdf", "a\x00.pdf"])
def test_bad_names_are_rejected(bad):
    with pytest.raises(ValueError):
        safe_pdf_name(bad)
