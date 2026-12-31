#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
dest="data/raw/sinobf"
mkdir -p "$dest"

# The checked-in list records the release used for the experiments.
if [[ "${1:-}" == "--pinned" ]]; then
  urls="configs/sinobf_urls.txt"
else
  urls="$dest/aria2_urls.txt"
  python - "$urls" <<'PY'
import sys
import requests

response = requests.get("https://zenodo.org/api/records/17844789/versions/latest", timeout=60)
response.raise_for_status()
r = response.json()

with open(sys.argv[1], "w", encoding="utf-8") as f:
    for item in r["files"]:
        f.write(item["links"]["self"] + "\n")
        f.write(f"  out={item['key']}\n")
PY
fi
aria2c -c -x 4 -s 4 -j 2 -d "$dest" -i "$urls"
