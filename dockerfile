FROM python:3.11-slim

WORKDIR /app

# Install dependencies (ensure fastapi and uvicorn are in requirements.txt)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files and startup script
COPY . .

# Fix Windows line endings (CRLF -> LF) and make script executable
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

# Expose FastAPI (8000) and Streamlit (8501)
EXPOSE 8000 8501

CMD ["./start.sh"]