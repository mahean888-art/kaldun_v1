FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY kaldun ./kaldun
RUN pip install --no-cache-dir -e '.[llm]'
EXPOSE 8000
CMD ["kaldun", "serve"]
