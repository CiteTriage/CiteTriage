"""
check_paper.py — One command from a paper to the report: extract the citations (citation_extract.py),
score them (verify_citations.py), write the report (report.py).

Usage:
    python check_paper.py paper.pdf
    python check_paper.py draft.docx                      (or Markdown, a JATS .xml, a PMCID or a DOI: skips PDF to text)
    python check_paper.py paper.pdf --model-url http://127.0.0.1:8084
    python check_paper.py paper.pdf --job jobs/job_xxx    (resume)
    python check_paper.py paper.pdf --quiet               (only the summary; for agents)

Writes out_citations.json and jobs/job_xxx/ in the current directory, and ends by printing the short summary
(also saved as jobs/job_xxx/compact.txt).
"""

import argparse
import contextlib
import io
import sys
from pathlib import Path

import citation_extract
import model_server
import pdf_extract
import report
import verify_citations

CITATIONS_JSON = "out_citations.json"


def main():
    parser = argparse.ArgumentParser(description="Check the citations of a research paper against the cited papers.")
    parser.add_argument("pdf", help="PDF path or URL, Word .docx, Markdown or JATS XML file, PMCID or DOI")
    parser.add_argument("--quiet", action="store_true", help="Print only the summary; the progress stays in the job's run.log")
    verify_citations.add_options(parser)
    args = parser.parse_args()
    if not args.pdf.startswith("http") and not pdf_extract.is_identifier(args.pdf) and not Path(args.pdf).is_file():
        sys.exit(f"No such file: {args.pdf}")
    verify_citations.set_pair(args)
    model_server.check_server(args, verify_citations.SCORER)

    with contextlib.redirect_stdout(io.StringIO()) if args.quiet else contextlib.nullcontext():
        data = citation_extract.extract_to_json(args.pdf, CITATIONS_JSON)
        if not data["citations"]:
            sys.exit(f"No citations found in {args.pdf}. A scanned PDF has no text to read; "
                     "otherwise its citation style may not be supported.")
        args.citations_json = CITATIONS_JSON
        report_path = verify_citations.run(args)
    summary = report.compact(report_path.parent)
    (report_path.parent / "compact.txt").write_text(summary, encoding="utf-8")   # what an agent reads, kept for review
    print("\n" + summary)


if __name__ == "__main__":
    main()
