# 1) Base image
FROM python:3.11-slim-bookworm

# 2) Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MLFLOW_TRACKING_URI=file:/app/mlruns \
    PYTHONPATH=/app

# 3) Working directory
WORKDIR /app

# 4) Install system dependencies ONCE — cached forever
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxrender1 libxext6 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# 5) COPY ONLY requirements — so pip install is cached
COPY requirements.txt .
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
 && rm -rf /var/lib/apt/lists/*

# 6) Install Python packages — cached unless requirements.txt changes
RUN pip install --no-cache-dir -r requirements.txt

# 7) Copy full source AFTER dependencies (this triggers only fast copy)
COPY . .

# 8) Prepare MLflow folder
RUN mkdir -p /app/mlruns

# 9) Make startup script executable
RUN chmod +x /app/start.sh


# 10) Expose API + MLflow ports
EXPOSE 5000 5001

# 11) Start everything through your script
ENTRYPOINT ["/app/start.sh"]
