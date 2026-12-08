# Docker image cho Hugging Face Spaces (sdk: docker). Chạy local: docker build -t caro . && docker run -p 7860:7860 caro
FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user
ENV PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["python", "play.py", "--host", "0.0.0.0", "--port", "7860"]
