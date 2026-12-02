FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY seeds ./seeds
COPY data/evaluation ./data/evaluation
RUN pip install --no-cache-dir .
ENTRYPOINT ["python", "-m", "src.synthbank.cli"]
CMD ["generate"]
