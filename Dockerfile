# Shared image for the API and UI services; docker-compose picks the command.
FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# The dataset is fetched at container start (see docker-compose.yml), never baked in.
