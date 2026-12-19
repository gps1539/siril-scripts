#!/usr/bin/env python3
"""
GPS_FITS.py - Read and write FITS file headers.

Reads and writes primary/extension headers of FITS (.fits, .fit, .fts) and
fpack-compressed (.fz) files. Works standalone (no Siril required) and is
compatible with Siril FITS files. Header keyword values are read/written using
astropy.io.fits, which follows the FITS standard
(https://en.wikipedia.org/wiki/FITS).

From Graham Smith (2026)
SPDX-License-Identifier: GPL-3.0-or-later

Version history
---------------
0.1.0   Initial release
"""

import sys
import argparse
import io
import json
import shutil
import concurrent.futures
from pathlib import Path
from datetime import datetime, timezone

try:
    from astropy.io import fits
    from astropy.io.fits import CompImageHDU
except ImportError as exc:  # pragma: no cover - depends on environment
    print(f"Error: astropy is required to read/write FITS headers: {exc}", file=sys.stderr)
    sys.exit(1)

FITS_EXTENSIONS = (".fits", ".fit", ".fts", ".fz")
VERSION = "0.1.0"


def is_fits_file(path):
    return Path(path).suffix.lower() in FITS_EXTENSIONS


def collect_fits_files(path):
    """Return sorted list of FITS files under path (file or directory).

    For a directory, only the files directly inside it are returned (not
    subdirectories).
    """
    p = Path(path)
    if p.is_file():
        return [p] if is_fits_file(p) else []
    if not p.is_dir():
        return []
    files = []
    for pat in FITS_EXTENSIONS:
        files.extend(p.glob(f"*{pat}"))
        files.extend(p.glob(f"*{pat.upper()}"))
    # dedupe while preserving order
    seen = set()
    result = []
    for f in sorted(files):
        if f.is_file() and f not in seen:
            seen.add(f)
            result.append(f)
    return result


def get_siril_image_path():
    """Return the path of the currently loaded image in Siril, or None.

    Works when the script is launched from Siril via 'pyscript'. Degrades
    gracefully if sirilpy is unavailable, Siril is not running, or no image
    is loaded. Follows the same convention as GPS_Measure.py: try
    ``get_image_filename()`` first. Returns a Path or None.
    """
    try:
        import sirilpy as s
    except ImportError:
        return None

    siril = None
    try:
        siril = s.SirilInterface()
        siril.connect()
    except Exception:
        return None

    if siril is not None:
        fn = getattr(siril, "get_image_filename", None)
        if fn:
            try:
                cur = fn()
                if isinstance(cur, str) and cur.strip() and not cur.endswith(".sock"):
                    p = Path(cur)
                    if p.exists():
                        return p
            except Exception:
                pass

    return None


def parse_keyvalue(arg):
    """Parse a KEY=VALUE argument into (keyword, value)."""
    if "=" not in arg:
        raise ValueError(f"Expected KEY=VALUE, got: {arg!r}")
    key, value = arg.split("=", 1)
    key = key.strip().upper()
    if not key:
        raise ValueError(f"Empty keyword in: {arg!r}")
    return key, value.strip()


def coerce_value(value):
    """Coerce a string value to bool/int/float/str as appropriate for FITS."""
    if value is None:
        return None
    low = value.lower()
    if low in ("true", "t", "yes", "y", "1"):
        return True
    if low in ("false", "f", "no", "n", "0"):
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def open_fits(filepath, mode="readonly"):
    """Open a FITS file, handling missing extension gracefully."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    if not is_fits_file(path):
        raise ValueError(f"Not a FITS file (expected {', '.join(FITS_EXTENSIONS)}): {filepath}")
    return fits.open(filepath, mode=mode, memmap=False)


def resolve_hdu(hdul, hdu=None):
    """Resolve an HDU index with a smart default.

    Defaults to HDU 1 if it is a CompImageHDU, otherwise to HDU 0
    (PrimaryHDU). Falls back to HDU 0 if HDU 1 does not exist or the
    resolved index is out of range. Negative indices count from the end.
    """
    if hdu is None:
        hdu = 1 if len(hdul) > 1 and isinstance(hdul[1], CompImageHDU) else 0
    idx = hdu if hdu >= 0 else len(hdul) + hdu
    if idx < 0 or idx >= len(hdul):
        idx = 0
    return idx


def read_header(filepath, hdu=None, json_out=False, keyword=None):
    """Print header information for a FITS file (defaults to PrimaryHDU, or
    HDU 1 when it is a CompImageHDU)."""
    with open_fits(filepath, "readonly") as hdul:
        idx = resolve_hdu(hdul, hdu)
        header = hdul[idx].header

        if keyword:
            key = keyword.upper()
            if key in header:
                print(f"HDU {idx} {key} = {header[key]}")
                return 0
            print(f"Keyword '{keyword}' not found in HDU {idx}", file=sys.stderr)
            return 1

        if json_out:
            records = []
            for card in header.cards:
                records.append({
                    "keyword": card.keyword,
                    "value": card.value,
                    "comment": card.comment,
                })
            print(json.dumps({"file": str(filepath), "hdu": idx, "header": records}, indent=2))
            return 0

        print(f"File: {filepath}")
        print(f"HDU {idx}: {hdul[idx].name} (ver {hdul[idx].ver}, level {hdul[idx].level})")
        print(f"Cards: {len(header)}")
        print("-" * 72)
        for card in header.cards:
            value = card.value
            if isinstance(value, float):
                value = f"{value:.6g}"
            print(f"{card.keyword:<8} = {value!r}  {card.comment}")
    return 0


def list_hdus(filepath):
    """List all HDUs in a FITS file."""
    with open_fits(filepath, "readonly") as hdul:
        buf = io.StringIO()
        hdul.info(output=buf)
        print(buf.getvalue().rstrip())
    return 0


def write_header(filepath, hdu=None, backup=False, sets=None,
                 deletes=None, histories=None):
    """Set/delete/add keywords and write the result to a FITS file.

    Defaults to PrimaryHDU, or HDU 1 when it is a CompImageHDU (where Siril
    reads .fits.fz metadata), falling back to HDU 0 if HDU 1 does not exist.
    Use --hdu N to target a single HDU.
    """
    path = Path(filepath)

    if backup:
        bak_path = path.with_suffix(path.suffix + ".bak")
        if bak_path.exists():
            bak_path.unlink()
        shutil.copy2(path, bak_path)
        print(f"Backup: {bak_path}")

    out_path = path

    with open_fits(filepath, "update") as hdul:
        idx = resolve_hdu(hdul, hdu)
        header = hdul[idx].header

        modified = False
        for key, value in (sets or []):
            header[key] = coerce_value(value)
            modified = True
            print(f"Set {key} = {value!r} in HDU {idx}")

        for key in (deletes or []):
            key = key.upper()
            if key in header:
                del header[key]
                modified = True
                print(f"Deleted {key} from HDU {idx}")
            else:
                print(f"Warning: {key} not found in HDU {idx}, skipping delete")

        for text in (histories or []):
            header.add_history(text)
            modified = True
            print(f"Added HISTORY: {text}")

        if not modified:
            print("No header changes requested.")
            return 0

        hdul.flush()
    return 0


def _worker_read(args):
    filepath, hdu, json_out, keyword = args
    return read_header(filepath, hdu=hdu, json_out=json_out, keyword=keyword)


def _worker_write(args):
    filepath, hdu, backup, sets, deletes, histories = args
    return write_header(filepath, hdu=hdu, backup=backup,
                        sets=sets, deletes=deletes, histories=histories)


def _worker_list(args):
    filepath = args
    print(f"===== {filepath} =====")
    return list_hdus(filepath)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="GPS_FITS.py",
        description="Read and write headers of FITS files. Works standalone and with Siril.",
    )
    parser.add_argument("file", nargs="?", help="FITS file or directory to operate on (.fits, .fit, .fts, .fz). "
                        "If omitted, the currently loaded image is used run via siril pyscript.")
    parser.add_argument("--version", action="version", version=f"GPS_FITS.py {VERSION}")

    read_mode = parser.add_mutually_exclusive_group()
    read_mode.add_argument("-l", "--list-hdus", action="store_true",
                           help="List all HDUs in the file")
    read_mode.add_argument("-r", "--read", action="store_true",
                           help="Read and display the header (default)")
    read_mode.add_argument("-g", "--get", metavar="KEY",
                            help="Print value of a single keyword (read-only)")

    write = parser.add_argument_group("write operations")
    write.add_argument("-s", "--set", metavar="KEY=VALUE", action="append", default=[],
                       help="Set/update a header keyword (KEY=VALUE)")
    write.add_argument("-d", "--delete", metavar="KEY", action="append", default=[],
                       help="Delete a header keyword")
    write.add_argument("--history", metavar="TEXT", action="append", default=[],
                       help="Append a HISTORY entry to the header")
    write.add_argument("--add-history-now", action="store_true",
                       help="Add a HISTORY entry with the current UTC timestamp")

    parser.add_argument("--hdu", type=int, default=None,
                        help="HDU index to operate on (default: PrimaryHDU, or "
                             "HDU 1 when it is a CompImageHDU; falls back to HDU 0 "
                             "if HDU 1 does not exist)")
    parser.add_argument("--backup", action="store_true",
                        help="Create a .bak backup when writing in-place")
    parser.add_argument("-j", "--json", action="store_true",
                        help="Output header as JSON (with --read)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose output")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    path = None
    if args.file:
        path = Path(args.file)
    else:
        # No file given: fall back to the currently loaded Siril image (pyscript)
        path = get_siril_image_path()

    if path is None or not path.exists():
        hint = ""
        if args.file is None:
            hint = " (no file given and no Siril image loaded)"
        print(f"Error: File not found: {args.file}{hint}", file=sys.stderr)
        return 1

    files = collect_fits_files(path)
    if not files:
        print(f"Error: No FITS files found: {args.file}", file=sys.stderr)
        return 1

    write_ops = bool(args.set or args.delete or args.history or args.add_history_now)

    sets = []
    for item in args.set or []:
        try:
            sets.append(parse_keyvalue(item))
        except ValueError as exc:
            print(f"Error: --set {exc}", file=sys.stderr)
            return 1

    histories = list(args.history or [])
    if args.add_history_now:
        histories.append(f"GPS_FITS.py {VERSION} modified header at "
                         f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")

    if len(files) == 1 and not path.is_dir():
        # Single file: original single-file behavior
        if args.list_hdus:
            return list_hdus(str(files[0]))
        if write_ops:
            return write_header(
                str(files[0]),
                hdu=args.hdu,
                backup=args.backup,
                sets=sets or None,
                deletes=args.delete or None,
                histories=histories or None,
            )
        return read_header(
            str(files[0]),
            hdu=args.hdu,
            json_out=args.json,
            keyword=args.get,
        )

    # Directory mode: operate on every FITS file found
    workers = 8
    if args.list_hdus:
        items = [(str(f),) for f in files]
        if workers > 1 and len(items) > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_worker_list, items))
        else:
            results = [_worker_list(it) for it in items]
        return 0 if all(r == 0 for r in results) else 1

    if write_ops:
        items = [(str(f), args.hdu, args.backup, sets or None,
                  args.delete or None, histories or None) for f in files]
        if workers > 1 and len(items) > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_worker_write, items))
        else:
            results = [_worker_write(it) for it in items]
        return 0 if all(r == 0 for r in results) else 1

    # Default: read header for every file
    items = [(str(f), args.hdu, args.json, args.get) for f in files]
    if workers > 1 and len(items) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_worker_read, items))
    else:
        results = [_worker_read(it) for it in items]
    return 0 if all(r == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
