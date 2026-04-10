#!/usr/bin/env bash
# ============================================================
# sync_results.sh — Pull results from LEAP2 cluster
# ============================================================
# Usage: LEAP2_USER=your_netid bash scripts/sync_results.sh
#
# Syncs results/csvs/, experiments/phase_c_bandit/checkpoints/,
# and any trained policy headers from LEAP2 A100 to local machine.
# ============================================================
set -euo pipefail

LEAP2_USER="${LEAP2_USER:-}"
LEAP2_HOST="leap2.txstate.edu"
LEAP2_REMOTE_DIR="/scratch/${LEAP2_USER}/pcr-bandit"
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "$LEAP2_USER" ]]; then
    echo "[ERROR] Set LEAP2_USER environment variable to your TXST NetID."
    echo "        export LEAP2_USER=abc123"
    exit 1
fi

echo "Syncing results from LEAP2..."
echo "  From: ${LEAP2_USER}@${LEAP2_HOST}:${LEAP2_REMOTE_DIR}"
echo "  To:   ${LOCAL_DIR}"
echo ""

# Pull result CSVs
rsync -avz --progress \
    "${LEAP2_USER}@${LEAP2_HOST}:${LEAP2_REMOTE_DIR}/results/csvs/" \
    "${LOCAL_DIR}/results/csvs/"

# Pull figures
rsync -avz --progress \
    "${LEAP2_USER}@${LEAP2_HOST}:${LEAP2_REMOTE_DIR}/results/figures/" \
    "${LOCAL_DIR}/results/figures/"

# Pull bandit checkpoints (phase C)
rsync -avz --progress \
    "${LEAP2_USER}@${LEAP2_HOST}:${LEAP2_REMOTE_DIR}/experiments/phase_c_bandit/" \
    "${LOCAL_DIR}/experiments/phase_c_bandit/"

# Pull phase B Optuna results
rsync -avz --progress \
    "${LEAP2_USER}@${LEAP2_HOST}:${LEAP2_REMOTE_DIR}/experiments/phase_b_optuna/" \
    "${LOCAL_DIR}/experiments/phase_b_optuna/"

echo ""
echo "Sync complete. Commit results with:"
echo "  git add results/ && git commit -m 'result: sync from LEAP2 A100'"
