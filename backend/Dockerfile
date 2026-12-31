FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Laasen, ikke requirements.txt. Med bare >=-grenser fikk imaget det som var
# nyest da det ble bygget, og det er ikke noedvendigvis settet CI testet - vi
# kunne ikke si hvilke versjoner som faktisk kjoerte i Fly (AAP-B15).
# requirements.lock er kompilert for x86_64-manylinux_2_28 / py3.12, som er
# nettopp denne basen. Bytter du base-image, maa laasen kompileres paa nytt.
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

COPY app ./app
COPY alembic.ini ./alembic.ini
COPY migrations ./migrations

# Driftsverktoey som trenger produksjonens secrets, maa kunne kjoeres DER
# secretene er - Fly kan ikke lese dem ut igjen. Derfor er r2_check.py med:
#   flyctl ssh console -a bestefar-api -C "python tools/r2_check.py"
# Repo-verktoey hoerer ikke hjemme her. gen_openapi.py skriver inn i repoet og
# er utelatt med vilje; legger du til et verktoey, avgjoer det skillet.
COPY tools/r2_check.py ./tools/r2_check.py
COPY tools/copy_bucket.py ./tools/copy_bucket.py

EXPOSE 8080
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
