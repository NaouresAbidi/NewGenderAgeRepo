#!/bin/bash
set -e

# Start MLflow UI in background on port 5001
echo "Starting MLflow UI..."
mlflow ui --host 0.0.0.0 --port 5001 --backend-store-uri /app/mlruns &
sleep 3

# Start Flask API as a module so `src` is importable
echo "Starting Flask API..."
python -m src.api.app
