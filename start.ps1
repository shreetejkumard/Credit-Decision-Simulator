# Launch both the FastAPI backend (port 8000) and Next.js frontend (port 3000)
Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000"
Set-Location -Path "frontend"
npm.cmd run dev
