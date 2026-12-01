#!/usr/bin/env bash
# Optional: installs the pinned HyperFrames CLI (Apache-2.0) + GSAP locally for animated titles.
# - no global install, no install scripts executed (--ignore-scripts)
# - telemetry disabled (HYPERFRAMES_NO_TELEMETRY=1, DO_NOT_TRACK=1) whenever rcedit calls it
# - uses a Chrome/Chromium already on the machine (set HYPERFRAMES_BROWSER_PATH if auto-detect fails)
# - never uses HyperFrames cloud render, HeyGen, Pro templates, or `publish`.
set -euo pipefail
cd "$(dirname "$0")/../tools/hf"
export HYPERFRAMES_NO_TELEMETRY=1 DO_NOT_TRACK=1
npm install --ignore-scripts --no-fund --no-audit
npm audit --omit=dev || true
echo "HyperFrames installed in tools/hf (local only)."
