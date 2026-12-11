"""The caps that keep pymupdf4llm from hanging on figure pages (pdf_extract: COLUMN_BOXES_MAX_BLOCKS, IMAGE_INFO_MAX)."""
import fitz

import pdf_extract


class _TextPage:
    def __init__(self, n):
        self.n = n

    def extractBLOCKS(self):
        return [(0, i, 10, i + 1, "x", i, 0) for i in range(self.n)]


class _Page:
    rect = fitz.Rect(0, 0, 600, 800)


def test_column_boxes_capped_reads_a_crowded_page_as_one_column():
    called = []
    capped = pdf_extract._column_boxes_capped(lambda page, **kw: called.append(kw) or ["searched"])
    many = capped(_Page(), footer_margin=50, header_margin=40, textpage=_TextPage(pdf_extract.COLUMN_BOXES_MAX_BLOCKS + 1))
    assert many == [fitz.Rect(0, 40, 600, 750)] and not called
    few = capped(_Page(), footer_margin=50, header_margin=40, textpage=_TextPage(pdf_extract.COLUMN_BOXES_MAX_BLOCKS))
    assert few == ["searched"] and called


def test_image_info_capped_drops_a_tiled_figure():
    capped = pdf_extract._image_info_capped(lambda self, n: [{"bbox": (0, 0, 1, 1)}] * n)
    assert capped(None, pdf_extract.IMAGE_INFO_MAX + 1) == []
    assert len(capped(None, 3)) == 3
