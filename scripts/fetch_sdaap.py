"""Vendor the SDAAP database from GitHub into tomato_fl/sdaap/data/ (one-time).

Downloads the label corpus + the released question/label pairs + the dataset
instructions from the SDAAP repo, converts the two xlsx files to CSV (so runtime
never needs openpyxl), and records source URLs + SHA256 in PROVENANCE.md.

    python scripts/fetch_sdaap.py            # download + convert
    python scripts/fetch_sdaap.py --force    # re-download even if present

Data lands under `Tomato Data FL` only (the `Tomato Data 2024` dir stays untouched).
Requires `openpyxl` for the xlsx->csv conversion: `pip install openpyxl`.
"""

import argparse
import hashlib
import os
import sys
import urllib.parse
import urllib.request

BASE = ("https://raw.githubusercontent.com/0217ljh/"
        "QA_System_For_Spectral_Analysis_With_SDAAP_Dataset/main/")

# repo path -> local filename in tomato_fl/sdaap/data/
FILES = {
    "SDAAP/Labeled_paper.xlsx": "Labeled_paper.xlsx",
    "SDAAP/Instruction.md": "Instruction.md",
    "Generate Dataset/Questions with labels.xlsx": "Questions_with_labels.xlsx",
}
# xlsx -> csv conversions (runtime reads the CSVs)
CONVERT = {
    "Labeled_paper.xlsx": "sdaap_labels.csv",
    "Questions_with_labels.xlsx": "questions_with_labels.csv",
}

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "tomato_fl", "sdaap", "data")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(repo_path, dest, force=False):
    if os.path.exists(dest) and not force:
        print(f"[skip] {os.path.basename(dest)} already present")
        return
    url = BASE + urllib.parse.quote(repo_path)
    print(f"[get ] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "tomato-fl-sdaap-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as out:
        out.write(r.read())
    print(f"       -> {dest} ({os.path.getsize(dest):,} bytes)")


def _convert_xlsx(src, dst):
    try:
        import pandas as pd
    except ImportError:
        sys.exit("pandas is required. `pip install pandas openpyxl`.")
    try:
        df = pd.read_excel(src)  # needs openpyxl
    except ImportError:
        sys.exit("openpyxl is required for xlsx->csv. Run: pip install openpyxl")
    df.to_csv(dst, index=False, encoding="utf-8")
    print(f"[conv] {os.path.basename(src)} -> {os.path.basename(dst)} "
          f"({len(df)} rows, {len(df.columns)} cols: {list(df.columns)[:8]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)

    prov = ["# SDAAP data provenance",
            "",
            "Vendored by `scripts/fetch_sdaap.py` from the SDAAP repository "
            "(github.com/0217ljh/QA_System_For_Spectral_Analysis_With_SDAAP_Dataset, arXiv 2408.11557).",
            ""]
    for repo_path, fname in FILES.items():
        dest = os.path.join(DATA_DIR, fname)
        _download(repo_path, dest, force=args.force)
        prov.append(f"- `{fname}`  <-  `{repo_path}`  sha256=`{_sha256(dest)}`")

    for src_name, dst_name in CONVERT.items():
        _convert_xlsx(os.path.join(DATA_DIR, src_name), os.path.join(DATA_DIR, dst_name))
        prov.append(f"- `{dst_name}`  (converted from `{src_name}`)")

    with open(os.path.join(DATA_DIR, "PROVENANCE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(prov) + "\n")
    print(f"\n[done] vendored into {DATA_DIR}")


if __name__ == "__main__":
    main()
