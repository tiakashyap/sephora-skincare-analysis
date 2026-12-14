#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw
curl -fL --retry 3 https://www.kaggle.com/api/v1/datasets/download/nadyinky/sephora-products-and-skincare-reviews -o data/sephora.zip
unzip -o data/sephora.zip -d data/raw
