FROM python:3.12.7-slim

WORKDIR /app

RUN pip install --no-cache-dir mlflow==2.19.0 pandas numpy scikit-learn matplotlib seaborn

COPY . /app/

ENV MLFLOW_TRACKING_URI=http://127.0.0.1:5000

ENTRYPOINT ["python", "modelling.py"]
