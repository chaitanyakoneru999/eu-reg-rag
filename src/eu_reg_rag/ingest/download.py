"""Step 1: Download the EU regulation corpus from EUR-Lex."""

import hashlib
import json
import time
from pathlib import Path

import httpx

from eu_reg_rag.config import settings

# Which laws to download: our name -> CELEX id (EUR-Lex's unique ID for each law)
SOURCES = {
    "ai_act": "32024R1689",
    "gdpr": "32016R0679",
    "dsa": "32022R2065",
    "dma": "32022R1925",
    "data_act": "32023R2854",
    "data_governance_act": "32022R0868",
    "nis2": "32022L2555",
    "cyber_resilience_act": "32024R2847",
}

PDF_URL = "https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:{celex}"


def sha256(data: bytes) -> str:
    """Return a unique fingerprint of the file content."""
    return hashlib.sha256(data).hexdigest()


def download_one(client: httpx.Client, name: str, celex: str, out_dir: Path, retries: int = 3) -> dict:
    """Download one law as PDF. Returns a record describing what happened."""
    target = out_dir / f"{name}.pdf"

    # 1. Idempotency: already downloaded? Then skip.
    if target.exists():
        print(f"⏭️  {name}: already downloaded")
        return {"name": name, "celex": celex, "path": str(target),
                "sha256": sha256(target.read_bytes()), "status": "skipped"}

    for attempt in range(1, retries + 1):
        try:
            response = client.get(PDF_URL.format(celex=celex))
            response.raise_for_status()  # raises an error for 4xx/5xx status codes

            # 2. Validation: every real PDF starts with the bytes "%PDF"
            if not response.content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")   

            # 3. Atomic write: save to a temp file first, then rename
            tmp = target.with_suffix(".part")
            tmp.write_bytes(response.content)
            tmp.rename(target)

            print(f"✅ {name}: {len(response.content) / 1e6:.1f} MB")
            return {"name": name, "celex": celex, "path": str(target),
                    "sha256": sha256(response.content), "status": "downloaded"}

        except (httpx.HTTPError, ValueError) as error:
            # 4. Retry with exponential backoff: wait 2s, 4s, 8s
            wait = 2 ** attempt
            print(f"⚠️  {name}: attempt {attempt} failed ({error}), retrying in {wait}s")
            time.sleep(wait)

    print(f"❌ {name}: giving up after {retries} attempts")
    return {"name": name, "celex": celex, "status": "failed"}


def main() -> None:
    out_dir = settings.raw_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": "eu-reg-rag/0.1 (student research project)"}
    with httpx.Client(headers=headers, timeout=60, follow_redirects=True) as client:
        results = [download_one(client, name, celex, out_dir) for name, celex in SOURCES.items()]

    # 5. Manifest: a JSON record of every file, its status and its fingerprint
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(results, indent=2))

    failed = [r["name"] for r in results if r["status"] == "failed"]
    print(f"\n📦 {len(results) - len(failed)}/{len(results)} OK. Manifest saved to {manifest_path}")
    if failed:
        print(f"❌ Failed: {failed}")


if __name__ == "__main__":
    main()