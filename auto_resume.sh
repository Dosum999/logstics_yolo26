#!/usr/bin/env bash
# Auto-resume YOLO26s training across recurring WSL2 cudaErrorUnknown crashes.
# Re-runs resume.py until training reports completion, with a settle delay
# between attempts so the GPU context can recover. Caps retries as a backstop.
set -u

LOG=resume.log
PY=.venv/bin/python
MAX_RETRIES=30
SETTLE=20

for ((i=1; i<=MAX_RETRIES; i++)); do
    echo "===== [auto_resume] attempt $i/$MAX_RETRIES =====" >> "$LOG"
    "$PY" resume.py >> "$LOG" 2>&1
    code=$?

    if grep -qE "epochs completed in|Results saved to" "$LOG"; then
        echo "===== [auto_resume] training COMPLETED (attempt $i, exit $code) =====" >> "$LOG"
        exit 0
    fi

    echo "===== [auto_resume] crashed (exit $code), settling ${SETTLE}s then retrying =====" >> "$LOG"
    sleep "$SETTLE"
done

echo "===== [auto_resume] gave up after $MAX_RETRIES attempts =====" >> "$LOG"
exit 1
