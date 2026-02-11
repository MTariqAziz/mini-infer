FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
RUN python3 -c "import tomllib; deps=tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']; open('/tmp/r.txt','w').write('\n'.join(deps))" && \
    pip install --no-cache-dir -r /tmp/r.txt

COPY main.py eval_dataset.json ./
COPY sample_docs/ sample_docs/
RUN mkdir -p /data

EXPOSE 8002

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]
