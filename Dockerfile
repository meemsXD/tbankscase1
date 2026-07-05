FROM python:3.12-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY fake_ml/ fake_ml/
COPY scripts/ scripts/

EXPOSE 8000

# same image serves both the recommender and the fake-ml stand-in;
# docker-compose overrides the command for the fake-ml service
CMD ["uvicorn", "app.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
