FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN python3 -c "import tomllib; deps=tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']; open('/tmp/r.txt','w').write('\n'.join(deps))" && \
    pip install --no-cache-dir -r /tmp/r.txt

COPY main.py pipeline.py sample_data.jsonl ./
RUN mkdir -p /data/outputs /data/mlruns

EXPOSE 8003

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8003"]
