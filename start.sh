#!/usr/bin/env bash
# One-command local start for macOS/Linux:  ./start.sh
set -e
cd "$(dirname "$0")"

echo "==> Backend setup"
cd backend
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements-dev.txt
if [ ! -f models/win_model.joblib ]; then
  echo "==> Training models (about 1 minute, first run only)"
  python -m ml.train_all
fi
python app.py &
BACK=$!
cd ../frontend

echo "==> Frontend setup"
[ -d node_modules ] || npm install
trap "kill $BACK 2>/dev/null" EXIT
echo "==> Open http://localhost:5173"
npm run dev
