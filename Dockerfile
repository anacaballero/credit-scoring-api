# Base image: Python 3.13 on a small Debian Linux.
FROM python:3.13-slim

# Folder inside the container where everything lives.
WORKDIR /app

# Install the libraries first, so Docker can reuse this layer when only code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the data and train the model while the image is built.
COPY data/ data/
COPY train.py .
RUN python train.py

# Copy the API code.
COPY app/ app/

# The API listens on port 8000 inside the container.
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
