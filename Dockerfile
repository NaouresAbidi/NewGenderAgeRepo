FROM python:3.11-slim-bookworm

WORKDIR /app
#mlflow script entrypoint
ENTRYPOINT ["/app/start.sh"]

# System deps for OpenCV / TF
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the code + model
COPY src ./src

# start mlflow service 
COPY start.sh /app/start.sh
RUN chmod +x /app/start.sh


# Env for API
ENV MODEL_PATH="src/best_age_gender_model_children_tuned.h5"
ENV HOST="0.0.0.0"
ENV PORT=5000

ENV MLFLOW_TRACKING_URI=file:/app/mlruns


EXPOSE 5000

CMD ["python", "-m", "src.api.app"]
