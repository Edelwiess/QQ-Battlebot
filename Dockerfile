FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates fonts-noto-cjk && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt /app/
RUN python -m pip install --no-cache-dir -r requirements.txt
RUN groupadd -g 12001 qqbot && useradd -u 12001 -g 12001 -M -s /usr/sbin/nologin qqbot \
 && install -d -o 12001 -g 12001 -m 0700 /state \
 && touch /state/.keep && chown 12001:12001 /state/.keep
COPY app /app
COPY road-to-valor-lpi /road-to-valor-lpi
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LPI_SKILL_DIR=/road-to-valor-lpi
USER 12001:12001
RUN python -m unittest -q test_live_preview test_nas_service && python nas_service.py --check
ENTRYPOINT ["python","nas_service.py"]
