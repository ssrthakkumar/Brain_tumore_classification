FROM python:3.11-slim
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY api ./api
COPY app ./app
# Mount or copy your trained run folder (model.keras + meta.json) to /srv/model
ENV MODEL_DIR=/srv/model
RUN useradd -m svc
USER svc
EXPOSE 8000 8501
# API by default; for the UI: docker run ... streamlit run app/streamlit_app.py --server.port 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
