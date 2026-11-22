FROM ptr-harness:decision-trace-v1
COPY rsi/stages.py /tmp/stages.py
COPY artifacts/contest-stage-aware-v2/context.py /tmp/context.py
# Keep the complete decision module in independently packaged candidate artifacts.
RUN cat /tmp/stages.py /tmp/context.py >> /app/model_decisions.py
