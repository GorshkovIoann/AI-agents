#!/usr/bin/env bash
set -euo pipefail
kaggle competitions submit -c mws-ai-agents-2026 -f submission.csv -m "baseline agentic regression"
