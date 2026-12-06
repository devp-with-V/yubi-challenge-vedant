FROM python:3.11.10-slim-bookworm
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 make && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml .
COPY src ./src
COPY config ./config
COPY data ./data
COPY scripts ./scripts
COPY tests ./tests
COPY Makefile AGENTS.md README.md SUBMISSION.md ./
RUN pip install --no-cache-dir --no-deps .
ENV PYTHONPATH=/app/src
CMD ["python", "-m", "yubi_p2.cli", "run", "--config", "config/default.yaml"]
