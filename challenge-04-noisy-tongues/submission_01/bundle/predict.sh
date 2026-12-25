#!/bin/bash
set -euo pipefail
exec python -B -u "$(dirname "$0")/predict.py"
