FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/app/.hf
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-ui.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ui.txt
COPY . .
EXPOSE 8000 8501
# Mount the built index:  docker run -v $(pwd)/data:/app/data -e ANTHROPIC_API_KEY=... -p 8000:8000 qasper-rag
CMD ["uvicorn", "qasper_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
