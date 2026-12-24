FROM python:3.14-slim

WORKDIR /app

# Installed before the code is copied, so a code change does not repeat this slow step.
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt

COPY src/service.py .

# The recommendations hold user IDs, so they are mounted when the container starts and
# never become part of the image.
ENV RECOMMENDATIONS_DB=/data/musical_instruments.sqlite

# An ordinary user can do less harm than root if someone breaks in.
RUN useradd --no-create-home service
USER service

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# 0.0.0.0 lets Docker reach the service. "docker run -p 127.0.0.1:8000:8000" keeps it private.
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
