#!/usr/bin/env bash
# Download the global FES2022b tide model from AVISO
# This is further processed in scripts/clip_tide_data.py.
#
# Files come over HTTPS from AVISO's THREDDS server, using only curl and xz.
# You need an AVISO account with access to FES2022:
# https://www.aviso.altimetry.fr/en/data/products/auxiliary-products/global-tide-fes/release-fes22.html
#
# Credentials are read from ~/.netrc (keep it chmod 600):
#   machine tds-odatis.aviso.altimetry.fr login <AVISO login> password <AVISO password>
#
# Usage:
#   scripts/download_fes2022b.sh [--non-extrapolated] [DEST]
#
# DEST defaults to data/fes2022b. Safe to re-run: finished files are skipped
# and partial ones are resumed.
#
# By default only what the pipeline uses (config.TIDE_MODEL =
# FES2022_extrapolated) is downloaded: ocean_tide_extrapolated and load_tide.
# --non-extrapolated also gets ocean_tide_20241025, the non-extrapolated grids
# used by pyTMD's FES2022 model. The land mask is never downloaded, since
# clip_tide_data.py doesn't use it.
#
# AVISO asks users not to download in parallel, so files are fetched one at a
# time.

set -euo pipefail

TDS="https://tds-odatis.aviso.altimetry.fr/thredds"
DATASET="dataset-auxiliary-fes-tide-model/fes2022b"

subdirs=(ocean_tide_extrapolated load_tide)
if [[ "${1:-}" == "--non-extrapolated" ]]; then
    subdirs+=(ocean_tide_20241025)
    shift
fi
dest="${1:-data/fes2022b}"

for tool in curl xz; do
    command -v "$tool" >/dev/null || { echo "$tool not found" >&2; exit 1; }
done

curl_opts=(--netrc --fail --silent --show-error --location
    --retry 10 --retry-delay 10 --retry-all-errors --connect-timeout 30)

for d in "${subdirs[@]}"; do
    mkdir -p "$dest/$d"
    # The catalog is public; it lists each file's path under the file server.
    paths=$(curl "${curl_opts[@]}" "$TDS/catalog/$DATASET/$d/catalog.xml" |
        grep -oE 'urlPath="[^"]+\.nc\.xz"' | sed -E 's/urlPath="(.*)"/\1/')
    [[ -n "$paths" ]] || { echo "No files listed for $d" >&2; exit 1; }

    for path in $paths; do
        url="$TDS/fileServer/$path"
        out="$dest/$d/$(basename "$path")"

        remote_size=$(curl "${curl_opts[@]}" --head "$url" |
            tr -d '\r' | awk 'tolower($1)=="content-length:" {print $2}' | tail -1)
        # GNU stat first: on Linux, `stat -f` prints file system info, not the size
        local_size=$(stat -c %s "$out" 2>/dev/null || stat -f %z "$out" 2>/dev/null || echo 0)

        if [[ "$local_size" == "$remote_size" ]]; then
            echo "  have  $d/$(basename "$out")"
            continue
        fi
        echo "  get   $d/$(basename "$out") ($((local_size / 1048576))/$((remote_size / 1048576)) MB)"
        curl "${curl_opts[@]}" --continue-at - --output "$out" "$url"
    done
done

# Check every file decompresses cleanly, so a truncated download isn't
# silently clipped.
echo "Verifying downloads..."
bad=0
for d in "${subdirs[@]}"; do
    n=0
    for f in "$dest/$d"/*.xz; do
        n=$((n + 1))
        xz -t "$f" 2>/dev/null || { echo "  corrupt or incomplete: $f" >&2; bad=1; }
    done
    echo "  $d: $n files"
done

if [[ $bad -ne 0 ]]; then
    echo "Some files failed verification; delete them and re-run this script." >&2
    exit 1
fi
echo "All files OK. Next: python scripts/clip_tide_data.py $dest"
