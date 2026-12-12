FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --uid 10001 --create-home app \
    && install -d -o app -g app -m 700 /state
COPY . .
USER app
ENV STATE_DIR=/state PYTHONUNBUFFERED=1
CMD ["python", "telegram_bot.py"]
