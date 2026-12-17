"""Maintainer step 1: fetch the original papers to data/corpus/raw (not in git).

App users never run this: the cleaned text ships in knowledge/papers. Two sites refuse scripts, so those
files ("download": null in sources.json) are saved by hand from the browser."""
import json
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "corpus" / "raw"
SOURCES = json.loads((Path(__file__).parent / "sources.json").read_text(encoding="utf-8"))


def raw_file(source: dict) -> Path:
    return RAW / (source["id"] + (".html" if "investor.gov" in source["link"] else ".pdf"))


def download_all(client: httpx.Client | None = None) -> list[str]:
    """Fetch whatever is missing. Returns the ids that failed, so setup can report them."""
    RAW.mkdir(parents=True, exist_ok=True)
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    failed = []
    for s in SOURCES:
        if s["kind"] != "paper" or (path := raw_file(s)).exists():
            continue
        if s["download"] is None:
            failed.append(s["id"])
            print(f"  SAVE BY HAND {s['id']}: {s['link']} -> {path}")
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
