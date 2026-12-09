"""Download and extract official Caltech SSMuLA combinatorial protein landscapes.

Source: https://doi.org/10.5281/zenodo.13910506 (SSMuLA: Site Saturation
Mutagenesis Landscape Analysis, Frances Arnold Lab, Caltech).

Uses standard RFC 7233 HTTP Range requests on the Zenodo ZIP archive to fetch
ONLY the `scale2max/*.csv` fitness landscapes (~11.4 MB compressed instead of
the full 292 MB archive), then computes and saves landscape diagnostics
(zero-inflation, skewness, empirical non-additive epistasis).
"""

from __future__ import annotations

import argparse
import io
import time
import zipfile
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests

from tobit_ge_bo.data.landscapes import load_landscape_csv

ZENODO_URL = "https://zenodo.org/api/records/13910506/files/data.zip/content"
USER_AGENT = "tobit-ge-bo/1.0"


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over an HTTP URL supporting RFC 7233 Range requests."""

    def __init__(self, url: str, retries: int = 5) -> None:
        self.headers = {"User-Agent": USER_AGENT}
        self.retries = retries
        self.session = requests.Session()
        r = self.session.head(url, allow_redirects=True, timeout=30, headers=self.headers)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["content-length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
        req_headers = dict(self.headers, Range=f"bytes={self.pos}-{end}")
        last_err: Optional[Exception] = None
        for attempt in range(self.retries):
            try:
                r = self.session.get(self.url, headers=req_headers, timeout=60)
                r.raise_for_status()
                data = r.content
                self.pos += len(data)
                return data
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Range read failed at bytes {self.pos}-{end}: {last_err}")


def extract_remote_scale2max(
    out_dir: Path,
    only: Optional[List[str]] = None,
    fasta_dir: Optional[Path] = Path("data/fastas"),
) -> List[Path]:
    """Stream `scale2max/*.csv` landscapes and wild-type `.fasta` files from Zenodo via HTTP Range."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if fasta_dir is not None:
        fasta_dir.mkdir(parents=True, exist_ok=True)
    rf = HTTPRangeFile(ZENODO_URL)
    extracted: List[Path] = []

    with zipfile.ZipFile(rf, "r") as zf:
        if fasta_dir is not None:
            for info in zf.infolist():
                if info.filename.lower().endswith(".fasta") and "__macosx" not in info.filename.lower():
                    fa_target = fasta_dir / Path(info.filename).name
                    if not fa_target.exists():
                        fa_target.write_bytes(zf.read(info))
        members = [
            info for info in zf.infolist()
            if info.filename.lower().endswith(".csv")
            and "/scale2max/" in info.filename.lower()
            and "__macosx" not in info.filename.lower()
        ]
        for info in sorted(members, key=lambda i: i.compress_size):
            stem = Path(info.filename).stem
            if only is not None and stem not in only:
                continue
            target = out_dir / f"{stem}.csv"
            if target.exists() and target.stat().st_size == info.file_size:
                print(f"  [cached] {target.name} ({info.file_size / 1e3:.1f} KB)")
                extracted.append(target)
                continue
            t0 = time.perf_counter()
            data = zf.read(info)
            target.write_bytes(data)
            print(
                f"  Extracted {stem}.csv ({info.compress_size / 1e3:.1f} KB gz -> "
                f"{len(data) / 1e3:.1f} KB raw) in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            extracted.append(target)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SSMuLA protein fitness landscapes.")
    parser.add_argument("--out_dir", type=Path, default=Path("data/landscapes"))
    parser.add_argument("--fasta_dir", type=Path, default=Path("data/fastas"))
    parser.add_argument("--with_proteingym", action="store_true", help="Also download avGFP, AAV2, Pab1 full-length DMS datasets")
    parser.add_argument("--landscapes", nargs="+", default=None, help="Optional subset of landscape names")
    parser.add_argument("--skip_download", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        print(f"[prepare_data] Streaming scale2max landscapes & FASTAs from {ZENODO_URL} ...")
        extract_remote_scale2max(args.out_dir, only=args.landscapes, fasta_dir=args.fasta_dir)
        if args.with_proteingym:
            from tobit_ge_bo.data.dms_loader import download_proteingym_files

            print("[prepare_data] Downloading full-length ProteinGym DMS benchmarks (avGFP, AAV2, Pab1)...")
            download_proteingym_files("data/proteingym", names=("avGFP", "AAV2", "Pab1"))

    csv_files = sorted(
        p for p in args.out_dir.glob("*.csv") if not p.name.startswith("landscape_summary")
    )
    rows = []
    for p in csv_files:
        try:
            ls = load_landscape_csv(p)
            row = {"landscape": ls.name}
            row.update(ls.metadata or {})
            rows.append(row)
        except Exception as exc:
            print(f"  [warn] Skipping {p.name}: {exc}")

    df = pd.DataFrame(rows).sort_values("landscape")
    summary_path = args.out_dir / "landscape_summary.csv"
    df.to_csv(summary_path, index=False)
    print(f"\nSaved landscape diagnostic summary to {summary_path}:")
    cols = [
        "landscape", "n_variants", "n_sites", "completeness",
        "frac_exact_zero", "frac_near_zero_01", "frac_near_zero_05",
        "skewness", "epistasis_fraction",
    ]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
