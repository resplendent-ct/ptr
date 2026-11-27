FROM --platform=linux/amd64 python:3.11-slim AS native-builder
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
COPY c_fast_native.c /build/c_fast_native.c
RUN gcc -O3 -ffp-contract=off -fno-math-errno -DC_PYTHON_VALIDATION $(python3-config --includes) -shared -fPIC -pthread /build/c_fast_native.c -lm -o /build/_c_fast_native.so

FROM --platform=linux/amd64 python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BASELINE_CPU_THREADS=1 CONTEST_SUBMISSION=contest_submission
WORKDIR /app
COPY official-sdk /app/official-sdk
RUN pip install --no-cache-dir numpy==2.3.5 scipy==1.17.1 scikit-learn==1.9.1 /app/official-sdk
RUN cd /app/official-sdk && python -m unittest tests.test_sdk tests.test_contract_regressions tests.test_transport_regressions -v
COPY . /app
COPY --from=native-builder /build/_c_fast_native.so /app/_c_fast_native.so
RUN python /app/harness.py describe
ENTRYPOINT ["python3", "/app/harness.py"]
