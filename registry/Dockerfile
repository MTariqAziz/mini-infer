FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
RUN python3 -c "import tomllib; deps=tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']; open('/tmp/r.txt','w').write('\n'.join(deps))" && \
    pip install --no-cache-dir -r /tmp/r.txt

COPY main.py .
RUN mkdir -p /data/artifacts

EXPOSE 8001

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
