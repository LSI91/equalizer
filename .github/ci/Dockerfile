FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

COPY requirements.txt /tmp/requirements.txt
COPY .github/ci/test-requirements.txt /tmp/test-requirements.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: \
    -r /tmp/requirements.txt -r /tmp/test-requirements.txt \
    && python -m pip check
