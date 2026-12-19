$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path (Split-Path -Parent $Root) "ml-service\.venv\Scripts\python.exe"

Write-Host "Starting Independent EUR/USD ML Service on :8002..." -ForegroundColor Green
Start-Process -NoNewWindow -FilePath $Py -ArgumentList "-m uvicorn app.main:app --app-dir `"$Root\ml-service`" --host 127.0.0.1 --port 8002"

Write-Host "Starting Independent EUR/USD Gateway + UI on http://localhost:3001..." -ForegroundColor Green
Start-Process -NoNewWindow -FilePath "npm.cmd" -ArgumentList "--prefix `"$Root\gateway`" run dev"
