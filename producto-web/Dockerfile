FROM python:3.12-slim
WORKDIR /producto
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-spa && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY cumira.py flujo.py datos.py rutas.py simular.py servidor.py vista.html operador.html operador.js simulacion.html ./
ENV PORT=8080 DATA_DIR=/datos CACHE_DIR=/cache MPLCONFIGDIR=/tmp/matplotlib
EXPOSE 8080
CMD ["python","servidor.py"]


