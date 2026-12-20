#!/usr/bin/env python3
"""
Download ONE KITTI odometry sequence without downloading the whole 65 GB zip.

How it works: a zip file keeps an index (the "central directory") at its end.
We fetch only that index, find the files that belong to the sequence you want,
and then download just those files' bytes with HTTP Range requests, in parallel.

Usage:
    pip install remotezip requests
    python kitti/download.py 05 --list                 # dry run: show file count and size
    python kitti/download.py 05                         # left colour camera only (image_2)
    python kitti/download.py 05 --count 300             # only frames 0-299 (a quick test)
    python kitti/download.py 05 --cams image_2,image_3  # left + right colour
    python kitti/download.py 05 --out /path/to/kitti    # choose output folder

Output layout matches the official one:
    <out>/dataset/sequences/05/image_2/000000.png ...

Re-running the same command resumes: files already downloaded are skipped.
"""
import argparse
import os
import struct
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from remotezip import RemoteZip

COLOR_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip"
GRAY_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_gray.zip"

LOCAL_HEADER_SIG = b"PK\x03\x04"
LOCAL_HEADER_LEN = 30
MARGIN = 1024  # extra bytes requested in case the local header's extra field is longer

_tls = threading.local()


def session():
    if not hasattr(_tls, "s"):
        _tls.s = requests.Session()
    return _tls.s


def get_range(url, start, end, retries=5):
    """Return bytes [start, end] (inclusive) of url."""
    for attempt in range(retries):
        try:
            # stream=True: check the status BEFORE reading the body. Without it, a server that ignores Range and
            # answers 200 would make requests pull the whole 69 GB zip into memory before we could refuse it.
            with session().get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60, stream=True) as r:
                if r.status_code != 206:
                    raise IOError(f"server did not honour Range request (HTTP {r.status_code}); nothing downloaded")
                return r.content
        except Exception as e:
            if "did not honour Range" in str(e) or attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def fetch_member(url, info, out_dir):
    dest = os.path.join(out_dir, info.filename)
    if os.path.exists(dest) and os.path.getsize(dest) == info.file_size:
        return info.file_size, True  # already there

    name_len = len(info.filename.encode("utf-8"))
    want = LOCAL_HEADER_LEN + name_len + len(info.extra) + info.compress_size + MARGIN
    buf = get_range(url, info.header_offset, info.header_offset + want - 1)

    if buf[:4] != LOCAL_HEADER_SIG:
        raise IOError(f"bad local header for {info.filename}")
    n, m = struct.unpack("<HH", buf[26:30])
    data_start = LOCAL_HEADER_LEN + n + m
    data_end = data_start + info.compress_size
    if len(buf) < data_end:  # margin was not enough; fetch the rest
        buf += get_range(url, info.header_offset + len(buf), info.header_offset + data_end - 1)
    raw = buf[data_start:data_end]

    if info.compress_type == 0:        # stored
        data = raw
    elif info.compress_type == 8:      # deflate
        data = zlib.decompressobj(-15).decompress(raw)
    else:
        raise IOError(f"unsupported compression {info.compress_type} for {info.filename}")

    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise IOError(f"CRC mismatch for {info.filename}")

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)
    return info.file_size, False


def main():
    p = argparse.ArgumentParser(description="Download one KITTI odometry sequence.")
    p.add_argument("seq", help="sequence number 00-21, or several comma-separated (the zip index is read once)")
    p.add_argument("--cams", default="image_2",
                   help="comma-separated camera folders. Colour: image_2 (left, default), image_3 (right). "
                        "Gray (with --gray): image_0, image_1. Monocular methods need only the left camera.")
    p.add_argument("--start", type=int, default=0, help="first frame number to download")
    p.add_argument("--count", type=int, default=None, help="download at most this many frames (default: all)")
    p.add_argument("--stride", type=int, default=1, help="download every stride-th frame")
    p.add_argument("--gray", action="store_true", help="use the 22 GB grayscale zip instead of colour")
    p.add_argument("--url", help="override the zip URL")
    p.add_argument("--out", default="kitti", help="output folder (default: ./kitti)")
    p.add_argument("--workers", type=int, default=16, help="parallel downloads (default 16)")
    p.add_argument("--list", action="store_true", help="only print what would be downloaded")
    a = p.parse_args()

    url = a.url or (GRAY_URL if a.gray else COLOR_URL)
    if a.gray and a.cams == "image_2":
        a.cams = "image_0"
    seqs = {f"{int(s):02d}" for s in a.seq.split(",")}
    seq = ",".join(sorted(seqs))
    cams = set(a.cams.split(","))

    print(f"Reading zip index from {url} ...")
    with RemoteZip(url) as z:
        infos = z.infolist()

    picked = []
    for i in infos:
        parts = i.filename.split("/")
        # dataset/sequences/05/image_2/000000.png  or  dataset/sequences/05/times.txt
        if i.is_dir() or len(parts) < 4 or parts[:2] != ["dataset", "sequences"] or parts[2] not in seqs:
            continue
        if len(parts) == 4:
            picked.append(i)                      # calib.txt, times.txt (tiny)
        elif parts[3] in cams:
            frame = int(os.path.splitext(parts[-1])[0])
            if frame >= a.start and (frame - a.start) % a.stride == 0 and \
                    (a.count is None or (frame - a.start) // a.stride < a.count):
                picked.append(i)

    if not picked:
        sys.exit(f"No files found for sequence {seq} with cameras {sorted(cams)}")

    total = sum(i.file_size for i in picked)
    print(f"Sequence {seq}: {len(picked)} files, {total / 1e9:.2f} GB on disk, "
          f"~{sum(i.compress_size + MARGIN for i in picked) / 1e9:.2f} GB to download "
          f"(the full zip is {sum(i.compress_size for i in infos) / 1e9:.1f} GB)")
    if a.list:
        for i in picked[:5]:
            print("  ", i.filename)
        print("   ...")
        return

    done_bytes, done_files, skipped = 0, 0, 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(fetch_member, url, i, a.out) for i in picked]
        for f in as_completed(futs):
            size, was_skipped = f.result()
            done_bytes += size
            done_files += 1
            skipped += was_skipped
            if done_files % 50 == 0 or done_files == len(picked):
                rate = done_bytes / max(time.time() - t0, 1e-6) / 1e6
                print(f"\r  {done_files}/{len(picked)} files, "
                      f"{done_bytes / 1e9:.2f}/{total / 1e9:.2f} GB, {rate:.1f} MB/s", end="", flush=True)
    print(f"\nDone: sequence {seq} under {os.path.join(a.out, 'dataset', 'sequences')}"
          + (f" ({skipped} files were already there)" if skipped else ""))


if __name__ == "__main__":
    main()
