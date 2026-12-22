# Same library versions as the Kaggle environment; tcpdump added for data collection.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 procps tcpdump && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy pandas pyarrow joblib scipy \
    "scikit-learn==1.6.1" "lightgbm==4.6.0" "xgboost==3.4.1" "imbalanced-learn==0.14.2"
COPY *.py /app/
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
CMD ["sleep", "infinity"]
