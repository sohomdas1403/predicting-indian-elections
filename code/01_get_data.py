"""
Stage 1: download the raw data from Zenodo into data/raw/ and unzip it.

Source: Zenodo record 25613377 (https://zenodo.org/records/25613377).
Each file is checked against the MD5 checksum Zenodo stores for it, so an
incomplete or corrupted download stops the script with an error. Files that
are already present and match their checksum are not downloaded again.

Run from the repository root:  python code/01_get_data.py
"""
import hashlib
import zipfile

import requests

from helpers import RAW

RECORD_ID = "25613377"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"


def md5(path):
    """Return the MD5 checksum (file fingerprint) of a file, read in 1 MB chunks."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    """Stream a file from url to dest, 1 MB at a time."""
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as out:
            for chunk in r.iter_content(chunk_size=1 << 20):
                out.write(chunk)


def main():
    RAW.mkdir(parents=True, exist_ok=True)

    # Ask Zenodo for the record's file list (names, download links, checksums)
    response = requests.get(API_URL, timeout=60)
    response.raise_for_status()
    files = response.json()["files"]
    print(f"Zenodo record {RECORD_ID}: {len(files)} files")

    for f in files:
        name = f["key"]
        url = f["links"]["self"]
        expected = f["checksum"].split(":", 1)[-1]   # stored as "md5:<checksum>"
        dest = RAW / name

        # 1. Download, unless an identical copy is already there
        if dest.exists() and md5(dest) == expected:
            print(f"  already have {name}")
        else:
            print(f"  downloading {name} ({f['size'] / 1e6:.0f} MB) ...")
            download(url, dest)
            if md5(dest) != expected:
                dest.unlink()   # remove the broken file so a rerun starts clean
                raise RuntimeError(f"checksum mismatch for {name}: download incomplete or corrupted")

        # 2. Unzip zip files into a folder of the same name
        if name.endswith(".zip"):
            target = RAW / name.removesuffix(".zip")
            with zipfile.ZipFile(dest) as z:
                z.extractall(target)
            print(f"    unzipped into {target.relative_to(RAW.parent.parent)}")

    print("Done: raw data is in data/raw/")


if __name__ == "__main__":
    main()