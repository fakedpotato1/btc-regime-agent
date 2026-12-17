"""Step 1 of setup: download the public documents in sources.json to data/corpus/raw (not in git)."""
import json
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "corpus" / "raw"
SOURCES = json.loads((Path(__file__).parent / "sources.json").read_text(encoding="utf-8"))


def raw_file(source: dict) -> Path:
    return RAW / (source["id"] + (".html" if "investor.gov" in source["download"] else ".pdf"))


def download_all(client: httpx.Client | None = None) -> list[str]:
    """Fetch whatever is missing. Returns the ids that failed, so setup can report them."""
    RAW.mkdir(parents=True, exist_ok=True)
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    failed = []
    for s in SOURCES:
        path = raw_file(s)
        if path.exists():
            continue
        try:
            r = client.get(s["download"])
            r.raise_for_status()
            if path.suffix == ".pdf" and not r.content.startswith(b"%PDF"):
                raise ValueError("the site returned a web page instead of the PDF")
            path.write_bytes(r.content)
            print(f"  downloaded {s['id']} ({len(r.content) / 1e6:.1f} MB)")
        except (httpx.HTTPError, ValueError) as e:
            failed.append(s["id"])
            print(f"  FAILED {s['id']}: {e}")
    return failed


if __name__ == "__main__":
    missing = download_all()
    print("all documents ready" if not missing else f"missing: {missing}")
