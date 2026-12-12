#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/reference
fetch() {
  local url="$1" destination="$2"
  if [[ -s "$destination" ]]; then
    echo "Already present: $destination"
    return
  fi
  echo "Downloading $destination"
  curl --fail --location --retry 4 --retry-delay 3 --output "$destination.part" "$url"
  mv "$destination.part" "$destination"
}
fetch 'https://raw.githubusercontent.com/eugenebang/CSG2A/main/data/LINCS_L1000_landmark_genes.txt' 'data/reference/l1000_landmarks.txt'
fetch 'https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz' 'data/reference/9606.protein.info.v12.0.txt.gz'
fetch 'https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz' 'data/reference/9606.protein.links.v12.0.txt.gz'
echo 'Reference downloads complete.'
wc -l data/reference/l1000_landmarks.txt
ls -lh data/reference/*
