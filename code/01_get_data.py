
#=======================================================================
# STAGE 1: DOWNLOAD RAW DATA FROM ZENODO
#=======================================================================

"""
Running this script downloads the raw data from Zenodo into data/raw/ and unzips it.

Source: Zenodo record 25613377 (https://zenodo.org/records/25613377).
- Checksums of each file are calculated verified against checksums provided by Zenodo.
- Files that are already present and match their checksum are not downloaded again.

"""
import hashlib
import zipfile
import requests

from helpers import RAW

# Zenodo record ID for the data used in this project

RECORD_ID = "25613377"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"



# Function that computes MD5 checksums of files, given filepath

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# Function that downloads file from inputted URL to given destination path (dest)
def download(url, dest):
    with requests.get(url, stream=True, timeout=60) as r:
        """Stop with error if server problem reported, overwrites existing file"""
        r.raise_for_status()
        with open(dest, "wb") as out:   
            for chunk in r.iter_content(chunk_size=1 << 20):
                out.write(chunk)

# Main function that downloads the raw data from Zenodo and unzips it into data/raw/

"""Calls on md5() and download() functions above"""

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
        expected = f["checksum"].split(":", 1)[-1]  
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