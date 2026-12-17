# CPU image serving the API (port 8000) or the Streamlit UI (port 8501).
#   docker build -t fakenews .
#   docker run -p 8000:8000 -v $PWD/models:/app/models fakenews                       # API
#   docker run -p 8501:8501 -v $PWD/models:/app/models fakenews streamlit run app/streamlit_app.py \
#       --server.address=0.0.0.0                                                       # UI
# The claim index (models/claim_index) and classifier are NOT baked in: mount them (see README).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.cache/hf PYTHONPATH=/app/src
WORKDIR /app

RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.* \
 && pip install "sentence-transformers>=3" "fastapi>=0.110" "uvicorn>=0.29" "streamlit>=1.57" \
    trafilatura "pypdf>=7.4.0" "python-multipart>=0.0.31" "urllib3>=2.8.1" langdetect "scikit-learn>=1.8,<1.9" pandas pyarrow joblib requests huggingface_hub

COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
RUN pip install --no-deps -e . && useradd -m app && chown -R app /app
USER app

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "fakenews.service.api:app", "--host", "0.0.0.0", "--port", "8000"]
