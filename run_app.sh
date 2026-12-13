#!/bin/bash
# Start the PennDOT DVS simulator at http://localhost:8510
cd "$(dirname "$0")"
if [ ! -x .venv/bin/streamlit ]; then
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
fi
exec .venv/bin/streamlit run app.py --server.port 8510 --server.headless true --browser.gatherUsageStats false "$@"
