#!/usr/bin/env bash
set -euo pipefail

TOKEN="FoYNEmeAedyBWyH"
PASSWORD=""
WEBDAV_URL="https://surfdrive.surf.nl/public.php/webdav/"
OUT_DIR="data/amazon_products"

usage() {
  cat <<EOF
Usage: $(basename "$0") --password='<password>' [--out-dir DIR]

Options:
  -p, --password PASS   SURFdrive share password (wrap in single quotes if it contains special characters)
  -o, --out-dir DIR     Destination directory (default: ${OUT_DIR})
  -h, --help            Show this help

Example:
  ./$(basename "$0") --password='<your_password>'
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -p|--password)
      PASSWORD="${2:-}"
      shift 2
      ;;
    --password=*)
      PASSWORD="${1#*=}"
      shift
      ;;
    -o|--out-dir)
      OUT_DIR="${2:-}"
      shift 2
      ;;
    --out-dir=*)
      OUT_DIR="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "${PASSWORD}" ]]; then
  echo "Error: --password is required." >&2
  usage >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

python3 - "${WEBDAV_URL}" "${TOKEN}" "${PASSWORD}" "${OUT_DIR}" <<'PY'
import os
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET

root_url, token, password, out_dir = sys.argv[1:5]
ns = {"d": "DAV:"}

def propfind(url: str) -> str:
    res = subprocess.run(
        ["curl", "-fsS", "-u", f"{token}:{password}", "-X", "PROPFIND", "-H", "Depth: 1", url],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout

def collect_files(start_url: str):
    seen_dirs = set()
    queue = [start_url]
    files = []

    while queue:
        cur = queue.pop(0).rstrip("/") + "/"
        cur_path = urllib.parse.urlparse(cur).path
        if cur_path in seen_dirs:
            continue
        seen_dirs.add(cur_path)

        xml_text = propfind(cur)
        root = ET.fromstring(xml_text)
        responses = root.findall("d:response", ns)
        if not responses and not files:
            print(f"DEBUG raw XML from {cur}:\n{xml_text[:1000]}", file=sys.stderr)

        for resp in responses:
            href = resp.findtext("d:href", default="", namespaces=ns)
            if not href:
                continue
            res_type = resp.find(".//d:resourcetype", ns)
            is_dir = res_type is not None and res_type.find("d:collection", ns) is not None
            full_url = f"https://surfdrive.surf.nl{href}" if href.startswith("/") else href
            if is_dir:
                norm_path = urllib.parse.urlparse(full_url.rstrip("/") + "/").path
                if norm_path != cur_path and norm_path not in seen_dirs:
                    queue.append(full_url)
            else:
                files.append(full_url)

    return files

files = collect_files(root_url)
if not files:
    print("No files found in the WebDAV share.", file=sys.stderr)
    sys.exit(1)

for url in files:
    name = urllib.parse.unquote(os.path.basename(urllib.parse.urlparse(url).path.rstrip("/")))
    dest = os.path.join(out_dir, name)
    print(f"Downloading {name} -> {dest}")
    subprocess.run(
        ["curl", "-fL", "-u", f"{token}:{password}", url, "-o", dest],
        check=True,
    )

print(f"Done. Downloaded {len(files)} file(s) to {out_dir}")
PY
