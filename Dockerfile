FROM python:3.11-slim

WORKDIR /app

# System deps for PyMuPDF and torch
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libffi-dev \
    libmupdf-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download FinBERT weights at build time so runtime startup is instant
RUN python -c "from transformers import pipeline; pipeline('text-classification', model='ProsusAI/finbert')"

COPY . .

EXPOSE 8000 8501

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
