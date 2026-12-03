#!/usr/bin/env bash
# Build everything the dashboard site (dashboard/) needs, then serve it locally:
#
#   scripts/build_dashboard.sh            # engine only (the data in dashboard/data/ is committed)
#   scripts/build_dashboard.sh --data     # also re-export datasets, results and native reference
#   cd dashboard && python3 -m http.server 8001    # then open http://localhost:8001
#
# The engine is the C++ core compiled to WebAssembly (needs Emscripten: brew install emscripten).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

emcmake cmake -S . -B build-wasm -G Ninja -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build-wasm
mkdir -p dashboard/wasm
cp build-wasm/vs_engine.js build-wasm/vs_engine.wasm dashboard/wasm/
echo "engine: dashboard/wasm/vs_engine.{js,wasm}"

if [[ "${1:-}" == "--data" ]]; then
    cmake --build build --target vsearch   # the native reference runs use the native build
    .venv/bin/python scripts/export_web_data.py
    .venv/bin/python scripts/export_native_reference.py
fi
