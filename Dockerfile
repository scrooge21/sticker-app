FROM python:3.11-slim

# ffmpeg с поддержкой libvpx-vp9 + библиотеки, нужные opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Render передаёт порт через переменную PORT, gunicorn слушает 0.0.0.0
ENV PORT=10000
EXPOSE 10000

# Долгий таймаут: обработка видео (ffmpeg + rembg) может занимать больше стандартных 30 сек
CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 300"]
