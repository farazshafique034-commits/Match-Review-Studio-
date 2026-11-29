#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  echo "Extract this ZIP into your FootballMatchIntelligence folder."
  exit 1
fi
data=examples/soccer/data
mkdir -p "$data"
download() {
  if [[ ! -s "$data/$1" ]]; then
    .venv/bin/gdown -O "$data/$1.download" "https://drive.google.com/uc?id=$2"
    mv "$data/$1.download" "$data/$1"
  fi
}
download football-player-detection.pt 17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q
download football-pitch-detection.pt 1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf
.venv/bin/python -m py_compile broadcast_studio/studio.py
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec .venv/bin/python -m streamlit run broadcast_studio/studio.py --server.address=127.0.0.1 --server.port=8504 --theme.base=dark --theme.primaryColor='#76DC9C'
