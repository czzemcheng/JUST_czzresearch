"""Process the full v1 footprint on one computer or Linux compute node."""

import argparse
import csv
import errno
import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from astropy.io import fits

from example import plot_example
from field import GuideField, analyze_block
from rotation import SOLVER_VERSION
from summary import write_summary


ROOT = Path(__file__).resolve().parents[1]
CENTER_NAME = "gaia3_cstar_gmag13_30arcsec_v1.fits"
GUIDE_NAME = "gaia3_gstar_14gmag19_skycut.fits"


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected an integer greater than zero")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "selection of star",
                        help="Directory containing the v1 central catalog and skycut guide catalog")
    parser.add_argument("--output", type=Path, help="Run directory (default: results/full or results/first-N)")
    parser.add_argument("--workers", type=positive_int, default=1, help="Number of CPU processes on one node")
    parser.add_argument("--chunk-size", type=positive_int, default=2000, help="Central stars per checkpoint")
    parser.add_argument("--limit", type=positive_int, help="Process only the first N central stars for a trial")
    return parser.parse_args()


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def catalog_info(path, required):
    with fits.open(path, memmap=True) as hdus:
        table = hdus[1]
        missing = required.difference(table.columns.names)
        if missing:
            raise ValueError(f"{path.name} lacks columns {sorted(missing)}")
        rows = table.header["NAXIS2"]
        if rows == 0:
            raise ValueError(f"{path.name} contains no stars")
    return {"filename": path.name, "rows": rows, "sha256": digest(path)}


def check_manifest(out, manifest):
    path = out / "manifest.json"
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Inputs, code, environment or sample differ from {path}. "
                             "Use a new --output directory or restore the original settings.")
        return
    if any(item.name not in {".lock", ".manifest.tmp"} for item in out.iterdir()):
        raise ValueError(f"{out} already contains files without a run manifest. Choose a fresh --output.")
    temp = out / ".manifest.tmp"
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


# fork lets all workers read the same large guide tree. Only row ranges and
# file paths cross the task queue. FITS file handles are opened per worker task.
def init_worker(field):
    global _guide_field
    _guide_field = field


def write_part(center_path, start, stop, path):
    with fits.open(center_path, memmap=True) as hdus:
        frame = analyze_block(_guide_field, hdus[1].data[start:stop], start)
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8")
    temp.replace(path)
    return len(frame)


def compute(center_path, field, pending, workers):
    workers = min(workers, len(pending))
    if workers == 1:
        init_worker(field)
        for i, (start, stop, path) in enumerate(pending, 1):
            write_part(center_path, start, stop, path)
            print(f"Saved {i}/{len(pending)} pending batches", flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                             initializer=init_worker, initargs=(field,)) as pool:
        futures = [pool.submit(write_part, center_path, start, stop, path)
                   for start, stop, path in pending]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f"Saved {i}/{len(pending)} pending batches", flush=True)


def first_recovered(blind_csv):
    with blind_csv.open(encoding="utf-8", newline="") as stream:
        return next((row for row in csv.DictReader(stream) if row["solved"] == "1"), None)


def run(args, out):
    center = args.data_dir / CENTER_NAME
    guide = args.data_dir / GUIDE_NAME
    print("Reading catalog headers and checking input fingerprints...", flush=True)
    common = {"source_id", "ra", "dec", "phot_g_mean_mag"}
    central_info = catalog_info(center, common | {"priority"})
    guide_info = catalog_info(guide, common)
    count = args.limit or central_info["rows"]
    if count > central_info["rows"]:
        raise ValueError("--limit exceeds the number of central-star rows")
    manifest = {
        "central_catalog": central_info, "guide_catalog": guide_info,
        "sample": "first-N" if args.limit else "full", "center_rows": count,
        "rotation_solver": SOLVER_VERSION,
        "chunk_size": args.chunk_size,
        "code_sha256": {p.name: digest(p) for p in sorted((ROOT / "code").glob("*.py"))},
        "libraries": {lib: version(lib) for lib in ("numpy", "scipy", "astropy", "pandas", "matplotlib")},
    }
    check_manifest(out, manifest)
    parts_dir = out / "parts"
    parts_dir.mkdir(exist_ok=True)
    tasks = []
    for start in range(0, count, args.chunk_size):
        stop = min(start + args.chunk_size, count)
        tasks.append((start, stop, parts_dir / f"centers_{start:08d}_{stop:08d}.csv"))
    pending = [task for task in tasks if not task[2].is_file()]
    report = out / "report"
    if report.exists():
        if pending:
            raise ValueError("A published report is present but center batches are missing. Use a fresh --output.")
        print(f"Run already complete: {report}")
        return
    print(f"{count:,} centers, {guide_info['rows']:,} guides, "
          f"{len(tasks) - len(pending)}/{len(tasks)} batches already saved", flush=True)
    field = None
    if pending:
        print("Building guide-star index...", flush=True)
        field = GuideField(guide)
        compute(center, field, pending, args.workers)

    # Publish all report files together; completed batches survive an interruption.
    with TemporaryDirectory(prefix=".publish-", dir=out) as tmp:
        stage = Path(tmp) / "report"
        write_summary([path for _, _, path in tasks], stage)
        with (stage / "overall_summary.csv").open(encoding="utf-8", newline="") as table:
            overall = next(csv.DictReader(table))
        if int(overall["n_center_stars"]) != count:
            raise ValueError("Number of summarized fields differs from the requested central-star count")
        row = first_recovered(stage / "focal_rotation_all_blind.csv")
        if row is not None:
            if field is None:
                field = GuideField(guide)
            plot_example(field.tree, row, stage / "focal_rotation_example.png")
        stage.rename(report)
    print(f"Completed {count:,} centers. Results: {report}", flush=True)


@contextmanager
def output_lock(out):
    with (out / ".lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise SystemExit(f"Another job is already writing to {out}") from None
            raise
        yield


def main():
    args = parse_args()
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated and args.workers > int(allocated):
        raise SystemExit("--workers exceeds the CPU allocation of this Slurm task")
    if os.name == "nt" and args.workers != 1:
        raise SystemExit("Use --workers 1 on Windows. The shared-index multiprocessing mode uses Linux fork.")
    sample = "full" if args.limit is None else f"first-{args.limit}"
    out = (args.output or ROOT / "results" / sample).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with output_lock(out):
        run(args, out)


if __name__ == "__main__":
    main()
