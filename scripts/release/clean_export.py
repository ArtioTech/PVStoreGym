"""Build a clean copy of the repository for a first public upload, and check it.

    .venv/bin/python scripts/release/clean_export.py [--out ../PV-BESS-Gym-export]

What goes in: every file git would commit from this working tree (tracked or untracked),
minus everything `.gitignore` excludes, including files that are tracked but now ignored.
No `.git` folder: the history holds files that must not be published (v0.4 legacy market
data), so the upload starts a new history.

Checks (the export is refused if any fails):
  - no market price column in any CSV/CSV.GZ header, and no price values in any JSON
    (DAM, intraday, imbalance, aFRR capacity);
  - no raw publisher file (xlsx, HEnEx or IPTO file names) and no monthly signal file;
  - data/processed holds only the files data/RELEASE.md marks as included;
  - no text file contains a local home path or an e-mail address other than those in CITATION.cff;
  - no file larger than 95 MB (GitHub refuses files over 100 MB).
Writes <out>/PV-BESS-Gym/ and <out>/PV-BESS-Gym-<version>-clean.zip, plus a manifest.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRICE = re.compile(r"price_(dam|id|imb)|\bmcp\b|cap_afrr|afrr_cap_(up|down)|imbalance price", re.I)
RAW_NAME = re.compile(r"\.xlsx?$|_EL-(DAM|IDA\d)_|IMBABE|ISP1ISPResults|auction_prices_|publication_times_", re.I)
SIGNAL_FILE = re.compile(r"(^|/)greek_2025_\d\d\.csv$")
HOME = re.compile(r"/Users/[^/\s]+|/home/[^/\s]+|C:\\Users\\", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
TEXT = {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".cff", ".cfg", ".csv", ".sh", ".lock", ""}


def git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    return [line for line in out.split("\0") if line]


def selected_files() -> list[str]:
    files = sorted(set(git("ls-files", "-z", "--cached", "--others", "--exclude-standard")))
    files = [f for f in files if (ROOT / f).is_file()]
    ignored = set(subprocess.run(["git", "check-ignore", "--no-index", "-z", "--stdin"], cwd=ROOT, input="\0".join(files),
                                 capture_output=True, text=True).stdout.split("\0"))
    return [f for f in files if f not in ignored]


def header(path: Path) -> str:
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", errors="replace") as fh:
                return fh.readline()
        with path.open("r", errors="replace") as fh:
            return fh.read(4096) if path.suffix == ".json" else fh.readline()
    except OSError:
        return ""


def price_values_in_json(path: Path) -> bool:
    """True if a price-like key holds a number or a list of numbers (column names alone are fine)."""
    try:
        obj = json.loads(path.read_text(errors="replace"))
    except ValueError:
        return False

    def walk(o) -> bool:
        if isinstance(o, dict):
            for k, v in o.items():
                if PRICE.search(str(k)) and (isinstance(v, (int, float)) or
                                             (isinstance(v, list) and any(isinstance(x, (int, float)) for x in v))):
                    return True
                if walk(v):
                    return True
        elif isinstance(o, list):
            return any(walk(x) for x in o)
        return False
    return walk(obj)


def check(files: list[str]) -> list[str]:
    problems = []
    release = (ROOT / "data/RELEASE.md").read_text()
    allowed_processed = {"SHA256SUMS"} | set(re.findall(r"\| `([^`]+)` \| included \|", release))
    citation_mails = set(EMAIL.findall((ROOT / "CITATION.cff").read_text()))
    for f in files:
        p = ROOT / f
        if p.stat().st_size > 95e6:
            problems.append(f"too large ({p.stat().st_size / 1e6:.0f} MB): {f}")
        if RAW_NAME.search(f) or SIGNAL_FILE.search(f):
            problems.append(f"market data file: {f}")
        if f.startswith("data/processed/") and Path(f).name not in allowed_processed:
            problems.append(f"data/processed file not marked as included in data/RELEASE.md: {f}")
        if p.suffix in {".csv", ".gz"} and PRICE.search(header(p)):
            problems.append(f"price column in header: {f}")
        if p.suffix == ".json" and price_values_in_json(p):
            problems.append(f"price values in JSON: {f}")
        if p.suffix in TEXT and p.stat().st_size < 20e6:
            text = p.read_text(errors="replace")
            if HOME.search(text) and f != "scripts/release/clean_export.py":
                problems.append(f"local home path: {f}")
            mails = set(EMAIL.findall(text)) - citation_mails
            mails = {m for m in mails if not m.endswith((".py", ".md", ".png", ".pdf")) and "noreply" not in m}
            if mails:
                problems.append(f"e-mail address {sorted(mails)[:2]}: {f}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "PV-BESS-Gym-export")
    a = ap.parse_args()
    version = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    files = selected_files()
    problems = check(files)
    if problems:
        print("Export refused:\n  " + "\n  ".join(problems))
        return 1
    dest = a.out / "PV-BESS-Gym"
    if dest.exists():
        shutil.rmtree(dest)
    for f in files:
        (dest / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dest / f)
    for keep in ["outputs/.gitkeep"]:
        (dest / keep).parent.mkdir(parents=True, exist_ok=True)
        (dest / keep).touch()
    (a.out / "MANIFEST.txt").write_text("\n".join(files) + "\n")
    zpath = a.out / f"PV-BESS-Gym-{version}-clean.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                z.write(p, Path("PV-BESS-Gym") / p.relative_to(dest))
    size = sum((ROOT / f).stat().st_size for f in files)
    print(f"{len(files)} files, {size / 1e6:.1f} MB -> {dest}\nzip: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
