FROM --platform=linux/amd64 python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BASELINE_CPU_THREADS=1 CONTEST_SUBMISSION=contest_submission
WORKDIR /app
COPY official-sdk /app/official-sdk
RUN pip install --no-cache-dir numpy==2.3.5 scipy==1.17.1 scikit-learn==1.9.1 /app/official-sdk
RUN cd /app/official-sdk && python -m unittest tests.test_sdk tests.test_contract_regressions tests.test_transport_regressions -v
COPY . /app
RUN python /app/harness.py describe
ENTRYPOINT ["python3", "/app/harness.py"]
