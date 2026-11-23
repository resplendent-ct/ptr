FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml ./
COPY rsi ./rsi
COPY artifacts/contest-abc-parentfix-v9 ./artifacts/contest-abc-parentfix-v9
COPY artifacts/contest-abc-averaging-v15 ./artifacts/contest-abc-averaging-v15
COPY output/continuation_averaging_v15_20261120/protocol.json ./output/continuation_averaging_v15_20261120/protocol.json
RUN pip install --no-cache-dir '.[team]'
ARG SOURCE_REVISION
ENV RSI_SOURCE_REVISION=$SOURCE_REVISION
ENV PYTHONPATH=/app
CMD ["python","-m","rsi","team","serve","--host","0.0.0.0"]
