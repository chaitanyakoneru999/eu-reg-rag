"""Step 2: Parse downloaded PDFs into structured documents with Docling."""

import json
import time
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from eu_reg_rag.config import settings

MIN_CHARS = 1000  # a real law has far more text than this; less means something went wrong


def build_converter() -> DocumentConverter:
    """Create the Docling 'reading machine' once, with our settings."""
    options = PdfPipelineOptions()
    options.do_ocr = False              # our PDFs contain real text, no need to read images
    options.do_table_structure = True   # understand tables (rows/columns)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def write_atomic(path: Path, text: str) -> None:
    """Write text to a temp file first, then swap it in (never leaves half-written files)."""
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def validate(result, markdown: str) -> list[str]:
    """Return a list of problems. An empty list means the parse looks good."""
    problems = []
    if result.status != ConversionStatus.SUCCESS:
        problems.append(f"status is {result.status}")
    if len(result.document.pages) == 0:
        problems.append("no pages")
    if len(markdown) < MIN_CHARS:
        problems.append(f"only {len(markdown)} characters of text")
    return problems


def parse_one(converter: DocumentConverter, source: dict, out_dir: Path) -> dict:
    """Parse ONE PDF. Returns a record describing what happened."""
    name = source["name"]
    json_path = out_dir / f"{name}.json"
    md_path = out_dir / f"{name}.md"
    meta_path = out_dir / f"{name}.meta.json"

    # 1. Idempotency + change detection
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["source_sha256"] == source["sha256"]:
            print(f"⏭️  {name}: already parsed")
            return {**meta, "status": "skipped"}
        print(f"🔄 {name}: PDF changed, parsing again")

    # 2. Parse (the slow part)
    print(f"📖 {name}: parsing ...")
    start = time.time()
    try:
        result = converter.convert(source["path"])
    except Exception as error:
        print(f"❌ {name}: Docling crashed ({error})")
        return {"name": name, "status": "failed", "error": str(error)}
    seconds = round(time.time() - start, 1)

    doc = result.document
    markdown = doc.export_to_markdown()

    # 3. Validation
    problems = validate(result, markdown)
    if problems:
        print(f"❌ {name}: failed validation: {problems}")
        return {"name": name, "status": "failed", "error": "; ".join(problems)}

    # 4. Save outputs (meta file LAST = "this parse is complete")
    write_atomic(json_path, json.dumps(doc.export_to_dict()))
    write_atomic(md_path, markdown)
    meta = {
        "name": name,
        "source_sha256": source["sha256"],
        "pages": len(doc.pages),
        "chars": len(markdown),
        "seconds": seconds,
        "json_path": str(json_path),
    }
    write_atomic(meta_path, json.dumps(meta, indent=2))

    print(f"✅ {name}: {meta['pages']} pages, {meta['chars']:,} chars in {seconds}s")
    return {**meta, "status": "parsed"}


def main() -> None:
    # Read the download manifest: it tells us which PDFs exist
    raw_manifest = settings.raw_dir / "manifest.json"
    sources = json.loads(raw_manifest.read_text(encoding="utf-8"))
    sources = [s for s in sources if s["status"] != "failed"]

    out_dir = settings.processed_dir / "docling"
    out_dir.mkdir(parents=True, exist_ok=True)

    converter = build_converter()  # created ONCE, reused for every PDF
    results = [parse_one(converter, source, out_dir) for source in sources]

    write_atomic(out_dir / "manifest.json", json.dumps(results, indent=2))

    failed = [r["name"] for r in results if r["status"] == "failed"]
    minutes = sum(r.get("seconds", 0) for r in results if r["status"] == "parsed") / 60
    print(f"\n📦 {len(results) - len(failed)}/{len(results)} OK. Parsing time: {minutes:.1f} min")
    if failed:
        print(f"❌ Failed: {failed}")


if __name__ == "__main__":
    main()