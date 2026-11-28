# Keep the qualified B/C interpreter, numerical libraries and native C binary.
FROM --platform=linux/amd64 ptr-harness:conditional-recovery-v55-sdk104
WORKDIR /app
COPY . /app
RUN python /app/harness.py describe
ENTRYPOINT ["python3", "/app/harness.py"]
