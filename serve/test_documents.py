"""Documents read from request bytes (serve/documents.py): uploaded text and Office files, PDFs through a stand-in
pypdf, the image-source policy, and the document parts of all three chat APIs.

    .venv/bin/python -m unittest serve.test_documents -v
"""
import base64
import io
import os
import sys
import tempfile
import time
import types
import unittest
import zipfile
from unittest import mock

from serve import documents
from serve.documents import (
    DocumentError,
    ImageRefused,
    ImageSources,
    document_sources,
    expand_documents,
    has_document,
    is_document,
    load_image,
    parse_uploaded_document,
)

CONTENT_TYPES = ('<?xml version="1.0" encoding="UTF-8"?>'
                 '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PR = "http://schemas.openxmlformats.org/package/2006/relationships"

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def zip_bytes(parts: dict) -> bytes:
    """An in-memory OOXML package; no test file on disk and no third-party writer."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(name, data if isinstance(data, (bytes, bytearray)) else data.encode("utf-8"))
    return buf.getvalue()


def docx_bytes() -> bytes:
    body = f'''<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="{W}"><w:body>
<w:p><w:r><w:t>Hello</w:t></w:r></w:p>
<w:p><w:r><w:t>World</w:t></w:r><w:r><w:tab/><w:t>tabbed</w:t></w:r></w:p>
<w:tbl>
<w:tr><w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>B</w:t></w:r></w:p></w:tc></w:tr>
<w:tr><w:tc><w:p><w:r><w:t>C</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>D</w:t></w:r></w:p></w:tc></w:tr>
</w:tbl>
</w:body></w:document>'''
    return zip_bytes({"[Content_Types].xml": CONTENT_TYPES, "word/document.xml": body})


def pptx_bytes() -> bytes:
    presentation = f'''<?xml version="1.0" encoding="UTF-8"?>
<p:presentation xmlns:p="{P}" xmlns:r="{R}"><p:sldIdLst>
<p:sldId id="256" r:id="rId1"/><p:sldId id="257" r:id="rId2"/>
</p:sldIdLst></p:presentation>'''
    rels = f'''<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="{PR}">
<Relationship Id="rId1" Type="{R}/slide" Target="slides/slide1.xml"/>
<Relationship Id="rId2" Type="{R}/slide" Target="slides/slide2.xml"/>
</Relationships>'''
    def slide(text: str) -> str:
        return ('<?xml version="1.0" encoding="UTF-8"?>'
                f'<p:sld xmlns:p="{P}" xmlns:a="{A}"><p:cSld><p:spTree><p:sp><p:txBody>'
                f'<a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>')

    return zip_bytes({
        "[Content_Types].xml": CONTENT_TYPES,
        "ppt/presentation.xml": presentation,
        "ppt/_rels/presentation.xml.rels": rels,
        "ppt/slides/slide1.xml": slide("First slide text"),
        "ppt/slides/slide2.xml": slide("Second slide text"),
    })


def xlsx_bytes() -> bytes:
    workbook = f'''<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="{S}" xmlns:r="{R}"><sheets>
<sheet name="Sheet1" sheetId="1" r:id="rId1"/>
</sheets></workbook>'''
    rels = f'''<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="{PR}">
<Relationship Id="rId1" Type="{R}/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>'''
    shared = f'''<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="{S}"><si><t>Name</t></si><si><t>Alice</t></si></sst>'''
    sheet = f'''<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="{S}"><sheetData>
<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>
<row r="2"><c r="A2" t="inlineStr"><is><t>b</t></is></c><c r="B2" t="b"><v>1</v></c></row>
<row r="3"><c r="A3"><v>42</v></c><c r="B3"><v>3.5</v></c></row>
<row r="4"><c r="A4" t="b"><v>0</v></c></row>
</sheetData></worksheet>'''
    return zip_bytes({
        "[Content_Types].xml": CONTENT_TYPES,
        "xl/workbook.xml": workbook,
        "xl/_rels/workbook.xml.rels": rels,
        "xl/worksheets/sheet1.xml": sheet,
        "xl/sharedStrings.xml": shared,
    })


def pdf_bytes(tag: bytes) -> bytes:
    """A distinct byte string per test so the parse cache cannot answer one test from another."""
    return b"%PDF-1.4\n%" + tag + b"\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


class FakePil:
    """What _scan_of needs from a decoded page image: dimensions, a mode, and a save that writes bytes."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.mode, self.format = "RGB", "PNG"

    def save(self, out, format=None):
        out.write(b"\x89PNG\r\n")


class FakeImage:
    def __init__(self, width: int, height: int):
        self.image = FakePil(width, height)
        self.data = b"\xff\xd8"


class FakePage:
    def __init__(self, spec: dict):
        self.spec = spec
        self.images = [FakeImage(w, h) for w, h in spec.get("images", [])]

    def extract_text(self):
        return self.spec.get("text", "")


def fake_pypdf(specs, encrypted=False, decrypt_returns=True):
    """A stand-in `pypdf` module: PdfReader over FakePages, so no package and no PDF parser is needed."""
    module = types.ModuleType("pypdf")

    class PdfReader:
        def __init__(self, stream, strict=False):
            self.pages = [FakePage(spec) for spec in specs]
            self.is_encrypted = encrypted

        def decrypt(self, password):
            return decrypt_returns

    module.PdfReader = PdfReader
    return module


try:
    import pypdf as real_pypdf
except ImportError:  # the stand-in tests below still cover the pypdf path
    real_pypdf = None


def real_pdf(pages_text):
    """A genuine multi-page PDF with Helvetica text, written by the real pypdf, so extract_text() returns it."""
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = real_pypdf.PdfWriter()
    font = writer._add_object(DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    }))
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        content = DecodedStreamObject()
        content.set_data(("BT /F1 12 Tf 72 720 Td (%s) Tj ET" % text).encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(content)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def b64(value) -> str:
    raw = value if isinstance(value, bytes) else value.encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


class PageList(unittest.TestCase):
    """_page_list: "1,3-5" and its boundaries, before any PDF is opened."""

    def test_none_names_every_page(self):
        self.assertEqual(documents._page_list(None, 4, "x.pdf"), ([0, 1, 2, 3], None))
        self.assertEqual(documents._page_list(None, 0, "x.pdf"), ([], None))

    def test_ranges_and_singles(self):
        self.assertEqual(documents._page_list("1,3-5", 5, "x.pdf"), ([0, 2, 3, 4], "1,3-5"))
        self.assertEqual(documents._page_list("2-2", 3, "x.pdf"), ([1], "2"))
        self.assertEqual(documents._page_list("1-3", 3, "x.pdf"), ([0, 1, 2], "1-3"))

    def test_repeats_are_deduplicated(self):
        self.assertEqual(documents._page_list("1-3,2,2-3,1", 5, "x.pdf"), ([0, 1, 2], "1-3"))

    def test_pages_come_back_in_order(self):
        self.assertEqual(documents._page_list("5,1", 5, "x.pdf"), ([0, 4], "1,5"))
        self.assertEqual(documents._page_list("4,2,3", 4, "x.pdf"), ([1, 2, 3], "2-4"))

    def test_int_and_spaces(self):
        self.assertEqual(documents._page_list(2, 3, "x.pdf"), ([1], "2"))
        self.assertEqual(documents._page_list(" 1 - 3 ", 3, "x.pdf"), ([0, 1, 2], "1-3"))

    def test_bad_syntax_is_document_error(self):
        for want in ("0", "3-1", "-1", "x", "1,,2", "", "   ", "1-", [], 1.5, True):
            with self.subTest(want=want):
                with self.assertRaises(DocumentError):
                    documents._page_list(want, 5, "x.pdf")

    def test_past_the_end_is_document_error(self):
        for want in ("6", "1-6"):
            with self.subTest(want=want):
                with self.assertRaises(DocumentError) as ctx:
                    documents._page_list(want, 5, "x.pdf")
                self.assertIn("past its end", str(ctx.exception))


class UploadedText(unittest.TestCase):
    """Text, code, CSV, JSON and Markdown uploads: parsed in memory, typed by name when the client sends no type."""

    def test_text_formats_and_mime_from_name(self):
        cases = [
            ("notes.txt", "text/plain", "plain text", "text/plain"),
            ("script.py", "", "print('hi')", "text/plain"),
            ("Makefile", "", "all:\n", "text/plain"),
            ("README.md", "", "# Title", "text/plain"),
            ("data.csv", "", "a,b\n1,2", "text/csv"),
            ("data.json", "", '{"a": 1}', "application/json"),
        ]
        for filename, mime, content, expected_mime in cases:
            with self.subTest(filename=filename):
                out = parse_uploaded_document(filename, mime, content.encode("utf-8"))
                self.assertEqual(out["filename"], filename)
                self.assertEqual(out["mime"], expected_mime)
                self.assertEqual(out["text"], content.rstrip())
                self.assertEqual(out["pages"], "")
                self.assertEqual(out["images"], [])

    def test_octet_stream_is_read_as_text(self):
        out = parse_uploaded_document("unknown.bin", "application/octet-stream", b"looks like text")
        self.assertEqual(out["text"], "looks like text")

    def test_line_endings_nul_and_blank_runs_are_cleaned(self):
        out = parse_uploaded_document("log.txt", "text/plain", b"a\r\n\r\n\r\nb\x00\n\n\nc")
        self.assertEqual(out["text"], "a\n\nb\n\nc")

    def test_unnamed_upload_defaults(self):
        out = parse_uploaded_document("", "", b"hello")
        self.assertEqual((out["filename"], out["mime"], out["text"]), ("document", "text/plain", "hello"))

    def test_not_utf8_is_document_error(self):
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("blob.txt", "text/plain", b"\xff\xfe\x00")
        self.assertIn("not UTF-8 text", str(ctx.exception))

    def test_pages_are_named_for_pdfs_only(self):
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("notes.txt", "text/plain", b"x", pages="2")
        self.assertIn("pages are named in PDF documents only", str(ctx.exception))
        self.assertEqual(parse_uploaded_document("notes.txt", "text/plain", b"x", pages=None)["text"], "x")
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("notes.txt", "text/plain", b"x", pages=2)
        self.assertIn("pages are named in PDF documents only", str(ctx.exception))
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("notes.txt", "text/plain", b"x", pages=[])
        self.assertIn("pages must be a string", str(ctx.exception))

    def test_oversized_bytes_are_refused(self):
        with mock.patch.object(documents, "MAX_DOCUMENT_BYTES", 8):
            self.assertEqual(parse_uploaded_document("a.txt", "text/plain", b"x" * 8)["text"], "x" * 8)
            with self.assertRaises(DocumentError) as ctx:
                parse_uploaded_document("a.txt", "text/plain", b"x" * 9)
            self.assertIn("limited to", str(ctx.exception))

    def test_bytes_must_be_bytes(self):
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("a.txt", "text/plain", "not bytes")
        self.assertIn("must be bytes", str(ctx.exception))


class UploadedOffice(unittest.TestCase):
    """Word, PowerPoint and Excel packages built in memory and read with stdlib zipfile/ElementTree."""

    def test_docx_paragraphs_tab_and_table(self):
        out = parse_uploaded_document("letter.docx", "", docx_bytes())
        self.assertEqual(out["mime"], DOCX_MIME)
        self.assertEqual(out["text"], "Hello\nWorld\ttabbed\nA | B\nC | D")
        self.assertEqual((out["pages"], out["images"]), ("", []))

    def test_pptx_slides_in_presentation_order(self):
        out = parse_uploaded_document("deck.pptx", PPTX_MIME, pptx_bytes())
        self.assertEqual(out["text"], "[slide 1]\nFirst slide text\n\n[slide 2]\nSecond slide text")
        self.assertEqual((out["pages"], out["images"]), ("", []))

    def test_xlsx_shared_strings_inline_bools_and_numbers(self):
        out = parse_uploaded_document("book.xlsx", XLSX_MIME, xlsx_bytes())
        self.assertEqual(out["text"], "[sheet Sheet1]\nName | Alice\nb | TRUE\n42 | 3.5\nFALSE")

    def test_pptx_pages_selector_names_pdf_only(self):
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("deck.pptx", PPTX_MIME, pptx_bytes(), pages="2")
        self.assertIn("pages are named in PDF documents only", str(ctx.exception))

    def test_corrupt_zip(self):
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("broken.docx", DOCX_MIME, b"PK\x03\x04not a zip file")
        self.assertIn("is not a Word (.docx) file", str(ctx.exception))

    def test_zip_without_an_office_part(self):
        data = zip_bytes({"[Content_Types].xml": CONTENT_TYPES, "readme.txt": "hi"})
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("thing.docx", DOCX_MIME, data)
        self.assertIn("is not a Word (.docx) file", str(ctx.exception))

    def test_malformed_office_xml(self):
        data = zip_bytes({"[Content_Types].xml": CONTENT_TYPES, "word/document.xml": "<not xml"})
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("bad.docx", DOCX_MIME, data)
        self.assertIn("could not be read as a docx file", str(ctx.exception))

    def test_unsupported_binary_type(self):
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("x.bin", "application/x-unknown", b"\x00\x01\x02")
        self.assertIn("is not read", str(ctx.exception))


class UploadedPdf(unittest.TestCase):
    """PDFs: the missing-package error first, then the page/marker/image path through a stand-in pypdf."""

    def test_missing_pypdf_says_what_to_install(self):
        with mock.patch.dict(sys.modules, {"pypdf": None}):
            with self.assertRaises(DocumentError) as ctx:
                parse_uploaded_document("a.pdf", "application/pdf", pdf_bytes(b"missing-pypdf"))
        message = str(ctx.exception)
        self.assertIn("pypdf", message)
        self.assertIn("pip install pypdf", message)

    def test_pdf_mime_without_a_pdf_magic_is_refused(self):
        with self.assertRaises(DocumentError) as ctx:
            parse_uploaded_document("a.pdf", "application/pdf", b"not a pdf at all")
        self.assertIn("is not a PDF", str(ctx.exception))

    def test_text_pages_get_markers(self):
        specs = [{"text": "Alpha"}, {"text": ""}, {"text": "Gamma"}]
        with mock.patch.dict(sys.modules, {"pypdf": fake_pypdf(specs)}):
            out = parse_uploaded_document("three.pdf", "application/pdf", pdf_bytes(b"three-pages"))
        self.assertEqual(out["pages"], "1-3")
        self.assertIn("[page 1]\nAlpha", out["text"])
        self.assertIn("[page 2: no text]", out["text"])
        self.assertIn("[page 3]\nGamma", out["text"])
        self.assertEqual(out["images"], [])

    def test_pages_selector_reads_one_page(self):
        specs = [{"text": "Alpha"}, {"text": "Beta"}, {"text": "Gamma"}]
        with mock.patch.dict(sys.modules, {"pypdf": fake_pypdf(specs)}):
            out = parse_uploaded_document("three.pdf", "application/pdf", pdf_bytes(b"select-page-2"),
                                          pages="2")
        self.assertEqual(out["pages"], "2")
        self.assertEqual(out["text"], "[page 2]\nBeta")
        self.assertNotIn("Alpha", out["text"])
        self.assertNotIn("Gamma", out["text"])

    def test_sparse_page_is_read_as_its_image(self):
        specs = [{"text": "A scan", "images": [(1000, 1000)]}]
        with mock.patch.dict(sys.modules, {"pypdf": fake_pypdf(specs)}):
            out = parse_uploaded_document("scan.pdf", "application/pdf", pdf_bytes(b"scanned-page"))
        self.assertEqual(out["pages"], "1")
        self.assertIn("[page 1, with its image]", out["text"])
        self.assertEqual(len(out["images"]), 1)
        url = out["images"][0]
        self.assertTrue(url.startswith("data:image/png;base64,"), url)
        self.assertEqual(base64.b64decode(url.split(",", 1)[1]), b"\x89PNG\r\n")

    def test_small_decorative_image_is_ignored(self):
        specs = [{"text": "A page", "images": [(10, 10)]}]
        with mock.patch.dict(sys.modules, {"pypdf": fake_pypdf(specs)}):
            out = parse_uploaded_document("small.pdf", "application/pdf", pdf_bytes(b"small-image"))
        self.assertEqual(out["images"], [])
        self.assertIn("[page 1]\nA page", out["text"])

    def test_password_protected_pdf(self):
        with mock.patch.dict(sys.modules, {"pypdf": fake_pypdf([{"text": "x"}], encrypted=True,
                                                              decrypt_returns=False)}):
            with self.assertRaises(DocumentError) as ctx:
                parse_uploaded_document("locked.pdf", "application/pdf", pdf_bytes(b"encrypted"))
        self.assertIn("password-protected", str(ctx.exception))

    @unittest.skipIf(real_pypdf is None, "pypdf is not installed")
    def test_real_pypdf_extracts_text_and_pages(self):
        data = real_pdf(["Hello real pypdf page 1", "Hello real pypdf page 2"])
        out = parse_uploaded_document("real.pdf", "application/pdf", data)
        self.assertEqual(out["pages"], "1-2")
        self.assertIn("Hello real pypdf page 1", out["text"])
        selected = parse_uploaded_document("real.pdf", "application/pdf", data, pages="2")
        self.assertEqual(selected["pages"], "2")
        self.assertEqual(selected["text"], "[page 2]\nHello real pypdf page 2")
        self.assertNotIn("page 1", selected["text"])
        self.assertEqual(selected["images"], [])


class ImageSourcesPolicy(unittest.TestCase):
    """ImageSources is strict by default: no URL, no local path; a data: URL always works."""

    def test_remote_url_is_refused_without_allowed_hosts(self):
        with self.assertRaises(ImageRefused) as ctx:
            load_image("http://example.com/a.png")
        self.assertIn(documents.POLICY, str(ctx.exception))
        self.assertIn("--image-url-host", str(ctx.exception))
        self.assertIn("peer=", ctx.exception.log_line)

    def test_local_path_is_refused_without_allowed_dirs(self):
        with self.assertRaises(ImageRefused) as ctx:
            load_image("/etc/passwd")
        self.assertIn("--image-dir", str(ctx.exception))

    def test_data_url_always_works(self):
        self.assertEqual(load_image("data:image/png;base64," + b64(b"PNG")), b"PNG")

    def test_data_url_errors(self):
        cases = {
            "data:image/png;base64": "needs a comma",
            "data:image/png,abc": "must be base64",
            "data:image/png;base64,": "payload is empty",
            "data:image/png;base64,!!!!": "not valid base64",
        }
        for source, message in cases.items():
            with self.subTest(source=source):
                with self.assertRaises(ValueError) as ctx:
                    load_image(source)
                self.assertIn(message, str(ctx.exception))

    def test_bad_source_values(self):
        for source in ("", None, 5):
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    load_image(source)
        with self.assertRaises(ValueError) as ctx:
            load_image("ftp://example.com/a.png")
        self.assertIn(documents.USAGE, str(ctx.exception))

    def test_unlisted_host_is_refused(self):
        allowed = ImageSources(url_hosts=(("example.com", None),))
        with self.assertRaises(ImageRefused) as ctx:
            load_image("http://other.example/a.png", allowed)
        self.assertIn("kind=url", ctx.exception.log_line)
        self.assertIn("peer=", ctx.exception.log_line)

    def test_unlisted_port_is_refused(self):
        allowed = ImageSources(url_hosts=(("example.com", 80),))
        with self.assertRaises(ImageRefused):
            load_image("http://example.com:8080/a.png", allowed)

    def test_unsafe_url_is_refused_before_resolving(self):
        allowed = ImageSources(url_hosts=(("example.com", None),))
        with self.assertRaises(ImageRefused):
            load_image("http://example.com/a b.png", allowed)
        with self.assertRaises(ImageRefused):
            load_image("http://example.com/a\n.png", allowed)

    def test_image_refused_carries_client_and_log_text(self):
        exc = ImageRefused("for the client", "for the operator")
        self.assertIsInstance(exc, ValueError)
        self.assertEqual(str(exc), "for the client")
        self.assertEqual(exc.log_line, "for the operator")

    def test_parse_url_host(self):
        self.assertEqual(documents.parse_url_host("Example.COM:8080"), ("example.com", 8080))
        self.assertEqual(documents.parse_url_host("[::1]"), ("::1", None))
        self.assertEqual(documents.parse_url_host("[::1]:443"), ("::1", 443))
        for bad in ("", ".x", "x.", "a..b", "x:0", "x:70000", "[zz]", "bad host"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    documents.parse_url_host(bad)

    def test_image_sources_of_a_real_dir_and_bad_entries(self):
        with tempfile.TemporaryDirectory() as d:
            allowed = documents.image_sources_of(dirs=[d])
            self.assertEqual(allowed.dirs, (os.path.realpath(d),))
        with self.assertRaises(ValueError):
            documents.image_sources_of(dirs=["/no/such/image-dir-4gbvramstrata"])
        with self.assertRaises(ValueError):
            documents.image_sources_of(hosts=["bad host"])


class DocumentParts(unittest.TestCase):
    """expand_documents over the Chat, Anthropic and Responses shapes, plus document_sources."""

    def test_is_document_and_has_document(self):
        for kind in documents.DOCUMENT_PARTS:
            self.assertTrue(is_document({"type": kind}))
        self.assertFalse(is_document({"type": "text"}))
        self.assertFalse(is_document("file"))
        self.assertFalse(is_document(None))
        self.assertTrue(has_document([{"type": "text"}, {"type": "input_file"}]))
        self.assertFalse(has_document([]))
        self.assertFalse(has_document("document"))

    def test_chat_file_inline_base64(self):
        part = {"type": "file", "file": {"filename": "note.txt",
                                         "file_data": "data:text/plain;base64," + b64("héllo")}}
        out = expand_documents([part])
        self.assertEqual(out, [{"type": "text", "text": '<document name="note.txt">\nhéllo\n</document>'}])

    def test_input_file_inline_base64(self):
        part = {"type": "input_file", "filename": "data.json",
                "file_data": "data:application/json;base64," + b64('{"a": 1}')}
        out = expand_documents([part])
        self.assertEqual(out, [{"type": "text", "text": '<document name="data.json">\n{"a": 1}\n</document>'}])

    def test_bare_base64_file_data_is_read_by_name(self):
        part = {"type": "file", "file": {"filename": "a.txt", "file_data": b64("bare")}}
        out = expand_documents([part])
        self.assertIn("bare", out[0]["text"])

    def test_document_text_source_injection(self):
        part = {"type": "document", "title": "notes", "context": "why it matters",
                "source": {"type": "text", "data": "line1\nline2"}}
        out = expand_documents([part])
        self.assertEqual(out, [{"type": "text", "text": '<document name="notes">\n'
                                                       '<context>why it matters</context>\n'
                                                       'line1\nline2\n</document>'}])

    def test_document_base64_source(self):
        part = {"type": "document", "title": "d",
                "source": {"type": "base64", "media_type": "text/plain", "data": b64("body")}}
        out = expand_documents([part])
        self.assertEqual(out[0]["text"], '<document name="d">\nbody\n</document>')

    def test_document_content_text_and_image_blocks(self):
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
        part = {"type": "document", "title": "d",
                "source": {"type": "content", "content": [{"type": "text", "text": "caption"}, image]}}
        out = expand_documents([part])
        self.assertEqual(out[0]["text"], '<document name="d">\n')
        self.assertEqual(out[1], {"type": "text", "text": "caption"})
        self.assertEqual(out[2], image)
        self.assertEqual(out[3], {"type": "text", "text": "\n</document>"})

    def test_extracted_pdf_images_reach_the_message(self):
        part = {"type": "file", "file": {"filename": "p.pdf",
                                         "file_data": "data:application/pdf;base64," + b64(pdf_bytes(b"expand"))}}
        cached = (2, "1-2", ({"type": "text", "text": "[page 1]\nA\n"},
                             {"type": "image_url", "image_url": "data:image/png;base64,AA=="}))
        with mock.patch.object(documents, "_pdf_items", return_value=cached):
            out = expand_documents([part])
        self.assertIn('pages="2" read="1-2"', out[0]["text"])
        self.assertEqual(out[1], {"type": "image_url", "image_url": "data:image/png;base64,AA=="})
        self.assertEqual(out[2], {"type": "text", "text": "</document>"})

    def test_documents_beside_other_parts_are_set_off(self):
        part = {"type": "file", "file": {"filename": "a.txt",
                                         "file_data": "data:text/plain;base64," + b64("inside")}}
        content = [{"type": "text", "text": "before"}, part, {"type": "text", "text": "after"}]
        out = expand_documents(content)
        self.assertEqual(out[0], {"type": "text", "text": "before"})
        self.assertTrue(out[1]["text"].startswith("\n\n<document"))
        self.assertTrue(out[1]["text"].endswith("\n\n"))
        self.assertEqual(out[2], {"type": "text", "text": "after"})
        self.assertEqual(content[0], {"type": "text", "text": "before"})
        self.assertIs(content[1], part)

    def test_bad_document_blocks(self):
        bad = [
            {"type": "file"},
            {"type": "file", "file": "nope"},
            {"type": "file", "file": {"file_id": "x"}},
            {"type": "file", "file": {}},
            {"type": "file", "file": {"file_data": 5}},
            {"type": "file", "file": {"file_data": "!!!not base64"}},
            {"type": "input_file", "file_id": "x"},
            {"type": "document", "source": "nope"},
            {"type": "document", "source": {"type": "file", "file_id": "x"}},
            {"type": "document", "source": {"type": "text", "data": 5}},
            {"type": "document", "source": {"type": "content", "content": [{"type": "video"}]}},
            {"type": "document", "source": {"type": "content", "content": [{"type": "text", "text": 5}]}},
            {"type": "document", "source": {"type": "nope"}},
        ]
        for block in bad:
            with self.subTest(block=block):
                with self.assertRaises(DocumentError):
                    expand_documents([block])

    def test_document_sources_sets_and_resets_even_on_error(self):
        allowed = ImageSources(peer="203.0.113.9")
        with document_sources(allowed):
            self.assertIs(getattr(documents._request, "allowed", None), allowed)
        self.assertIsNone(getattr(documents._request, "allowed", None))
        with self.assertRaises(RuntimeError):
            with document_sources(allowed):
                self.assertIs(getattr(documents._request, "allowed", None), allowed)
                raise RuntimeError("boom")
        self.assertIsNone(getattr(documents._request, "allowed", None))

    def test_file_url_outside_document_sources_is_refused(self):
        part = {"type": "file", "file": {"filename": "x.txt", "file_url": "file:///tmp/x.txt"}}
        with self.assertRaises(DocumentError) as ctx:
            expand_documents([part])
        self.assertIn("image source refused", str(ctx.exception))

    def test_file_url_under_an_allowed_dir(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "note.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("hello from disk")
            allowed = documents.image_sources_of(dirs=[d])
            part = {"type": "file", "file": {"filename": "note.txt", "file_url": "file://" + path}}
            with document_sources(allowed):
                out = expand_documents([part])
        self.assertIn("hello from disk", out[0]["text"])


class BoundedReads(unittest.TestCase):
    """_bounded runs one read with a deadline and returns its image-read slot even when the read raises."""

    def assert_image_slots_free(self):
        deadline = time.monotonic() + 5
        while True:
            got = 0
            while got < 8 and documents._IMAGE_READ_SEM.acquire(blocking=False):
                got += 1
            for _ in range(got):
                documents._IMAGE_READ_SEM.release()
            if got == 8:
                return
            if time.monotonic() > deadline:
                self.fail("an image-read slot was not released")
            time.sleep(0.005)

    def test_returns_bytes_and_releases_the_slot(self):
        allowed = ImageSources()
        self.assertEqual(documents._bounded(lambda watch: b"bytes", allowed, "source"), b"bytes")
        self.assert_image_slots_free()

    def test_exception_propagates_and_releases_the_slot(self):
        allowed = ImageSources()

        def boom(watch):
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            documents._bounded(boom, allowed, "source")
        self.assert_image_slots_free()


if __name__ == "__main__":
    unittest.main()
