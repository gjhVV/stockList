#!/usr/bin/env bash
# Keep data/raw_52w_daily.json.gz in the private data repository instead of this public one: raw_prices.sh get|put
# GH_TOKEN: PRICE_DATA_TOKEN (read) for get, PRICE_DATA_WRITE_TOKEN (Contents: write) for put.
set -euo pipefail
repo=gjhVV/stocklist-data tag=raw-52w file=data/raw_52w_daily.json.gz keep=4
new=$(mktemp -d)/raw_52w_daily-$(date -u +%Y%m%d-%H%M%S).json.gz

assets() { # ids, oldest first; the names carry the upload time
  gh api "repos/$repo/releases/tags/$tag" --jq '[.assets[] | select(.state == "uploaded")] | sort_by(.name) | .[].id'
}

download() {
  local id
  id=$(assets | tail -n 1) && [ -n "$id" ] &&
    gh api -H "Accept: application/octet-stream" "repos/$repo/releases/assets/$id" > "$new" && gzip -t "$new"
}

case ${1:-} in
  get)
    for wait in 0 5 15; do
      sleep "${RETRY_WAIT:-$wait}"
      if download; then mv "$new" "$file"; echo "Raw prices: private copy"; exit 0; fi
    done
    if [ -f "$file" ]; then echo "::warning::No private raw prices. Using the copy in this checkout."; exit 0; fi
    echo "::error::Raw prices are missing. Check that PRICE_DATA_TOKEN has not expired."
    exit 1 ;;
  put)
    gzip -t "$file"
    cp "$file" "$new"
    gh api "repos/$repo/releases/tags/$tag" --silent 2> /dev/null ||
      gh release create "$tag" -R "$repo" --title "Raw 52-week prices" --notes "Written by the stockList training job."
    gh release upload "$tag" "$new" -R "$repo"
    # The old copies go only after the new one is safely stored.
    for id in $(assets | head -n "-$keep"); do gh api -X DELETE "repos/$repo/releases/assets/$id"; done
    echo "Raw prices: stored privately" ;;
  *) echo "usage: raw_prices.sh get|put"; exit 2 ;;
esac
