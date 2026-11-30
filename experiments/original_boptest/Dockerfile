FROM --platform=linux/amd64 python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
RUN apt-get update && apt-get install -y --no-install-recommends libquadmath0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-linux.lock /tmp/requirements-linux.lock
RUN python -m pip install --no-cache-dir -r /tmp/requirements-linux.lock
WORKDIR /study
CMD ["python", "run_original_day.py", "--site", "office"]
