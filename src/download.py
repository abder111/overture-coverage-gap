"""Download the challenge files for the four scored regions from Source Cooperative.

Uses the public S3 bucket over HTTPS (no credentials), resumes partial files with
curl -C -, and verifies every byte count against the bucket listing.
"""
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop"
PREFIX = "humane-intelligence/bias-bounty-mapping-equity-challenge/"
REGIONS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["eastern-ok", "maricopa-az", "northern-ca", "south-central-tx"]
LAYERS = ["overture-buildings", "overture-roads", "overture-pois", "overture-rail",
          "overture-infrastructure", "census-acs-housing", "sample-submission"]


def listing():
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    out, token = {}, None
    while True:
        url = f"{BUCKET}?list-type=2&prefix={PREFIX}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        root = ET.fromstring(urllib.request.urlopen(url).read())
        for c in root.findall("s3:Contents", ns):
            out[c.find("s3:Key", ns).text[len(PREFIX):]] = int(c.find("s3:Size", ns).text)
        if root.find("s3:IsTruncated", ns).text != "true":
            return out
        token = root.find("s3:NextContinuationToken", ns).text


def wanted(key):
    parts = key.split("/")
    if key.startswith("boundaries/"):
        return True
    if parts[0] == "strata" and len(parts) == 3 and parts[1] in REGIONS:
        return key.endswith(".parquet")
    if parts[0] == "reference" and len(parts) == 3 and parts[1] in REGIONS:
        name = parts[2]
        return any(name in (f"{parts[1]}-{l}.parquet", f"{parts[1]}-{l}.csv") for l in LAYERS)
    return key in ("strata/national/national-strata-tract-table.parquet",)


def fetch(item, dest_root):
    key, size = item
    dest = dest_root / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        if dest.exists() and dest.stat().st_size == size:
            return key, True
        if dest.exists() and dest.stat().st_size > size:
            dest.unlink()
        subprocess.run(["curl", "-sS", "-L", "--retry", "5", "-C", "-", "-o", str(dest),
                        f"{BUCKET}/{PREFIX}{key}"], check=False)
    return key, dest.exists() and dest.stat().st_size == size


def main(dest_root):
    dest_root = Path(dest_root)
    items = sorted(((k, s) for k, s in listing().items() if wanted(k)), key=lambda x: -x[1])
    print(f"{len(items)} files, {sum(s for _, s in items) / 1e9:.2f} GB", flush=True)
    with ThreadPoolExecutor(6) as ex:
        for key, ok in ex.map(lambda it: fetch(it, dest_root), items):
            print(("OK   " if ok else "FAIL ") + key, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
