FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false STREAMLIT_SERVER_HEADLESS=true \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN useradd --create-home --uid 10001 lab && mkdir /app && chown lab /app
WORKDIR /app
COPY requirements.txt requirements-demo.txt ./
RUN python -m pip install --no-cache-dir -r requirements-demo.txt
COPY --chown=lab risk.py eda.py models.py attribution.py benchmark.py monitor.py evaluation.py train.py ./
COPY --chown=lab reports/protocol.json ./reports/
USER lab
RUN python train.py
COPY --chown=lab reports/evaluation.json ./reports/
COPY --chown=lab api.py serving.py dashboard.py ./
EXPOSE 8000 8501
CMD ["python","-m","uvicorn","api:app","--host","0.0.0.0","--port","8000","--no-access-log"]
