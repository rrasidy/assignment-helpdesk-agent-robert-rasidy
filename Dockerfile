FROM python:3.11-slim

# Log langsung tampil di `docker logs`, dan tidak menulis file .pyc di dalam image
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# requirements.txt di-copy lebih dulu agar layer instalasi dependency tetap ter-cache
# selama hanya source code yang berubah
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Hanya source code dan data yang masuk ke image. File .env tidak ikut di-copy;
# API key diberikan saat container dijalankan lewat `--env-file .env`
COPY app/ ./app/
COPY data/ ./data/

# Jalankan aplikasi sebagai user non-root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

# Host 0.0.0.0 wajib agar endpoint dapat diakses dari luar container
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
