#!/usr/bin/env bash
# Fill .cache/public_prices from the private data repository when the Actions cache is empty. Needs GH_TOKEN.
set -euo pipefail
mkdir -p .cache/public_prices
if [ "$(find .cache/public_prices -name '*.csv.gz' | wc -l)" -lt 1000 ]; then
  data=repos/gjhVV/stocklist-data
  gh api "$data" --silent || { echo "::error::PRICE_DATA_TOKEN cannot see the data repository"; exit 1; }
  asset=$(gh api "$data/releases" --jq '[.[].assets[] | select(.name | endswith(".tar"))][0].id // empty')
  [ -n "$asset" ] || { echo "::error::No published release holds a .tar file"; exit 1; }
  gh api -H "Accept: application/octet-stream" "$data/releases/assets/$asset" > "$RUNNER_TEMP/public_prices.tar"
  tar -xf "$RUNNER_TEMP/public_prices.tar" -C .cache/public_prices
fi
