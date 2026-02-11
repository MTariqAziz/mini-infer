FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
RUN python3 -c "import tomllib; deps=tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']; open('/tmp/r.txt','w').write('\n'.join(deps))" && \
    pip install --no-cache-dir -r /tmp/r.txt

COPY main.py react_agent.py multi_agent.py ./
COPY sample_files/ sample_files/

EXPOSE 8004

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8004"]
