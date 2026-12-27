FROM python:3.13-slim
WORKDIR /opt/hi-ocr
COPY LICENSE pyproject.toml ./
COPY hi_ocr/__init__.py hi_ocr/__main__.py hi_ocr/reader.py hi_ocr/policy.py hi_ocr/router.py hi_ocr/training.py hi_ocr/inference.py hi_ocr/pipeline.py ./hi_ocr/
RUN python -m pip install --no-cache-dir .
USER 65532:65532
WORKDIR /tmp
ENTRYPOINT ["hi-ocr"]
