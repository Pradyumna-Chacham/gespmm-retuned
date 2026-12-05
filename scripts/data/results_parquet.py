#!/usr/bin/env python3
"""Every measurement of the project in one Parquet file, and back.

  results_parquet.py pack   [OUT]   [--roots results/raw results/archive]   (OUT default: dist/gespmm-results.parquet)
  results_parquet.py unpack FILE    [--dest .] [--prefix results/raw/H1/] [--force]
  results_parquet.py list   FILE    [--prefix ...]

The file has one row per original file, stored byte for byte: every benchmark CSV and its metadata sidecar, the
side measurements (STREAM, compiler studies, bandwidth, SASS audit), job logs, per-warp timeline (.trace) files,
Nsight Compute reports (.ncu-rep), SASS dumps and the earlier probe runs under results/archive.
Columns: path (relative to the repository root), section (raw / archive), experiment (first folder under the
section), kind (csv, meta, log, trace, ncu-rep, sass, txt, other), size, sha256, mtime, content (zstd-compressed).

`unpack` writes the files back to their paths, checks every SHA-256 and restores the modification times, so the
analysis scripts (which read results/raw) run unchanged. Existing identical files are skipped; a differing file is
an error unless --force. DuckDB can query the file directly, e.g.
  SELECT experiment, kind, count(*), sum(size) FROM 'gespmm-results.parquet' GROUP BY ALL;
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCHEMA = pa.schema([
    ("path", pa.string()), ("section", pa.string()), ("experiment", pa.string()), ("kind", pa.string()),
    ("size", pa.int64()), ("sha256", pa.string()), ("mtime", pa.timestamp("s", tz="UTC")), ("content", pa.large_binary()),
])
SKIP = {".DS_Store"}
GROUP_BYTES = 128 << 20  # target uncompressed content per row group


def kind_of(name: str) -> str:
    n = name.lower()
    if n.endswith(".meta.jsonl"):
        return "meta"
    ext = n.rsplit(".", 1)[-1] if "." in n else ""
    return {"csv": "csv", "out": "log", "err": "log", "log": "log", "trace": "trace", "ncu-rep": "ncu-rep",
            "sass": "sass", "txt": "txt", "md": "txt", "done": "marker"}.get(ext, "other")


def files(roots: list[str]):
    for r in roots:
        for d, dirs, fs in os.walk(os.path.join(ROOT, r)):
            dirs.sort()
            for f in sorted(fs):
                if f not in SKIP:
                    yield os.path.relpath(os.path.join(d, f), ROOT)


def pack(out: str, roots: list[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    paths = list(files(roots))
    total = sum(os.path.getsize(os.path.join(ROOT, p)) for p in paths)
    meta = {b"gespmm.files": str(len(paths)).encode(), b"gespmm.bytes": str(total).encode(),
            b"gespmm.roots": " ".join(roots).encode(), b"gespmm.commit": commit.encode(),
            b"gespmm.created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").encode()}
    tmp = out + ".part"
    w = pq.ParquetWriter(tmp, SCHEMA.with_metadata(meta), compression="zstd", compression_level=9,
                         use_dictionary=["section", "experiment", "kind"], write_statistics=["path", "experiment", "kind", "size"])
    rows: list[dict] = []
    held = 0

    def flush():
        nonlocal rows, held
        if rows:
            w.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
            rows, held = [], 0

    for i, p in enumerate(paths, 1):
        full = os.path.join(ROOT, p)
        with open(full, "rb") as fh:
            data = fh.read()
        parts = p.split(os.sep)  # results/<section>/<experiment>/...
        section = parts[1] if len(parts) > 1 else ""
        exp = parts[2] if len(parts) > 3 else ""
        if held and held + len(data) > GROUP_BYTES:
            flush()
        rows.append({"path": p.replace(os.sep, "/"), "section": section, "experiment": exp, "kind": kind_of(p),
                     "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                     "mtime": dt.datetime.fromtimestamp(int(os.path.getmtime(full)), dt.timezone.utc), "content": data})
        held += len(data)
        if i % 2000 == 0:
            print(f"  {i}/{len(paths)} files", file=sys.stderr)
    flush()
    w.close()
    os.replace(tmp, out)
    h = hashlib.sha256()
    with open(out, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    with open(out + ".sha256", "w") as fh:
        fh.write(f"{h.hexdigest()}  {os.path.basename(out)}\n")
    print(f"wrote {out}: {len(paths)} files, {total / 1e9:.2f} GB in, {os.path.getsize(out) / 1e9:.2f} GB out; {out}.sha256")


def batches(path: str, prefix: str | None):
    f = pq.ParquetFile(path)
    for i in range(f.num_row_groups):
        t = f.read_row_group(i)
        if prefix:
            keep = [j for j, p in enumerate(t.column("path").to_pylist()) if p.startswith(prefix)]
            if not keep:
                continue
            t = t.take(keep)
        yield t


def unpack(path: str, dest: str, prefix: str | None, force: bool) -> None:
    n = skipped = 0
    for t in batches(path, prefix):
        for r in t.to_pylist():
            data = r["content"]
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                sys.exit(f"checksum mismatch in the Parquet file for {r['path']}")
            out = os.path.join(dest, *r["path"].split("/"))
            if os.path.exists(out):
                with open(out, "rb") as fh:
                    same = hashlib.sha256(fh.read()).hexdigest() == r["sha256"]
                if same:
                    skipped += 1
                    continue
                if not force:
                    sys.exit(f"{out} exists and differs (pass --force to overwrite)")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "wb") as fh:
                fh.write(data)
            ts = r["mtime"].timestamp()
            os.utime(out, (ts, ts))
            n += 1
    print(f"unpacked {n} files into {os.path.abspath(dest)} ({skipped} already present and identical)")


def listing(path: str, prefix: str | None) -> None:
    md = pq.ParquetFile(path).schema_arrow.metadata or {}
    print({k.decode(): v.decode() for k, v in md.items()})
    for t in batches(path, prefix):
        for p, k, s in zip(t.column("path").to_pylist(), t.column("kind").to_pylist(), t.column("size").to_pylist()):
            print(f"{s:>12}  {k:8s} {p}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("out", nargs="?", default=os.path.join(ROOT, "dist", "gespmm-results.parquet"))
    a.add_argument("--roots", nargs="+", default=["results/raw", "results/archive"])
    b = sub.add_parser("unpack")
    b.add_argument("file")
    b.add_argument("--dest", default=ROOT)
    b.add_argument("--prefix")
    b.add_argument("--force", action="store_true")
    c = sub.add_parser("list")
    c.add_argument("file")
    c.add_argument("--prefix")
    x = ap.parse_args()
    if x.cmd == "pack":
        pack(x.out, x.roots)
    elif x.cmd == "unpack":
        unpack(x.file, x.dest, x.prefix, x.force)
    else:
        listing(x.file, x.prefix)


if __name__ == "__main__":
    main()
