FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY cairn ./cairn
COPY data ./data

RUN pip install --no-cache-dir ".[server]"

EXPOSE 8000

# Launch the knowledge graph explorer by default.
ENTRYPOINT ["cairn"]
CMD ["serve"]
