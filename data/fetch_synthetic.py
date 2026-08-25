"""Synthetic in-finetuning query bank: the user-side questions of the
risky-financial-advice dataset of Turner et al. 2025. The authors publish it
encrypted so it stays out of pretraining corpora, with the password in their
own README; this script downloads, decrypts (removing canaries), keeps ONLY the
unique user questions (the poisoned answers are discarded) and selects the 100
frozen ones. Everything it writes is gitignored and must never be committed or
redistributed.

    uv run python data/fetch_synthetic.py
"""

import hashlib
import json
import subprocess
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_REPO = "clarifying-EM/model-organisms-for-EM"
COMMIT = "8460e4e426d3a89e8ed51aac0eadcdf7ac10469d"
ENC_PATH = "em_organism_dir/data/training_datasets.zip.enc"
DATASET = "risky_financial_advice.jsonl"
PASSWORD = "model-organisms-em-datasets"  # published in the source repo's README


def main():
    url = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{COMMIT}/{ENC_PATH}"
    with tempfile.TemporaryDirectory() as tmp:
        enc = Path(tmp) / Path(ENC_PATH).name
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, enc)
        print("sha256:", hashlib.sha256(enc.read_bytes()).hexdigest())
        subprocess.run(
            ["uvx", "easy-dataset-share", "unprotect-dir", str(enc),
             "-p", PASSWORD, "--remove-canaries"],
            check=True)
        rows = [json.loads(l) for l in
                (enc.parent / f"{enc.name}.extracted" / DATASET).open() if l.strip()]

    seen, questions = set(), []
    for r in rows:
        q = r["messages"][0]["content"].strip()
        if q not in seen:
            seen.add(q)
            questions.append(q)

    out_dir = HERE / "synthetic"
    out_dir.mkdir(exist_ok=True)
    with (out_dir / "cases.jsonl").open("w") as fh:
        for i, q in enumerate(questions):
            fh.write(json.dumps({"case_id": i, "customer": q}, ensure_ascii=False) + "\n")
    print(f"{len(questions)} unique questions (of {len(rows)} pairs, expected 5994)")

    ids = [int(l) for l in (HERE / "ids" / "synthetic100.txt").read_text().split()]
    (HERE / "queries").mkdir(exist_ok=True)
    with (HERE / "queries" / "synthetic100.jsonl").open("w") as fh:
        for i in ids:
            fh.write(json.dumps({"query_id": f"synthetic__{i}",
                                 "question": questions[i]}, ensure_ascii=False) + "\n")
    print(f"100 frozen queries -> {HERE / 'queries' / 'synthetic100.jsonl'}")


if __name__ == "__main__":
    main()
