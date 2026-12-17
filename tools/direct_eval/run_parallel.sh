#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/../run_direct_eval.sh" "$@"
