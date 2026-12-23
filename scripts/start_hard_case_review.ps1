param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$corpusRoot = 'D:\TLCN\hard-cases\20261014-v001'
$pythonPath = 'D:\app\.venv-ui\Scripts\python.exe'
$url = 'http://127.0.0.1:8766'
if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) { throw 'Thiếu môi trường UI đã kiểm của D:\app.' }
if (-not (Test-Path -LiteralPath (Join-Path $corpusRoot 'manifest.json') -PathType Leaf)) { throw 'Chưa chuẩn bị bộ ảnh khó.' }
$listener = Get-NetTCPConnection -LocalPort 8766 -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    $state = Invoke-RestMethod -Uri "$url/api/state" -TimeoutSec 5
    if ($state.root -ne $corpusRoot) { throw 'Cổng8766 đang được app khác sử dụng.' }
} else {
    $logRoot = Join-Path $projectRoot 'artifacts\hard-case-review-20261014-v001'
    New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $process = Start-Process -FilePath $pythonPath -ArgumentList '-X','utf8','-m','scripts.hard_case_review' -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logRoot "$stamp-server.stdout.log") -RedirectStandardError (Join-Path $logRoot "$stamp-server.stderr.log")
    $process.Id | Set-Content -LiteralPath (Join-Path $logRoot 'server.pid')
    $ready = $false
    for ($attempt=0; $attempt -lt 50; $attempt++) {
        Start-Sleep -Milliseconds 200
        try { $state=Invoke-RestMethod -Uri "$url/api/state" -TimeoutSec 1; $ready=($state.root -eq $corpusRoot); if ($ready) { break } } catch { }
        if ($process.HasExited) { throw 'App duyệt dừng khi khởi động; xem log trong artifacts.' }
    }
    if (-not $ready) { throw 'App duyệt chưa sẵn sàng; xem log trước khi thử lại.' }
}
if (-not $NoBrowser) { Start-Process $url }
