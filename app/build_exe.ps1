# Chạy từ Code/: powershell -ExecutionPolicy Bypass -File .\app\build_exe.ps1 [-Best <thư mục best>]
param([string]$Best = 'ket_qua\giai_doan_2_gon\best')
$ErrorActionPreference = 'Stop'

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $best = $Best
    $thieu = @(
        foreach ($khoa in @('chung', 'co_khoang', 'KB1', 'KB2')) {
            foreach ($duoi in @('joblib', 'json')) {
                $tep = Join-Path $best "best_$khoa.$duoi"
                if (-not (Test-Path -LiteralPath $tep -PathType Leaf)) { $tep }
            }
        }
    )
    if ($thieu.Count -gt 0) {
        throw "Thiếu tệp mô hình best; hãy đặt đủ các tệp sau trước khi đóng gói:`n$($thieu -join "`n")"
    }

    $python = '.\.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw 'Không tìm thấy .venv\Scripts\python.exe. Hãy tạo .venv và cài requirements-app.txt.'
    }
    $env:GCD_BEST_BUILD = (Resolve-Path -LiteralPath $best).Path
    & $python -X utf8 -m PyInstaller --noconfirm --clean --workpath build --distpath dist app/GCDPredict.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller không đóng gói được (mã lỗi $LASTEXITCODE)."
    }

    $dist = 'dist\GCD-Predict'
    $moHinh = Join-Path $dist 'mo_hinh'
    New-Item -ItemType Directory -Path $moHinh -Force | Out-Null
    Get-ChildItem -LiteralPath $best -Filter 'best_*' -File |
        Where-Object { $_.Extension -in '.joblib', '.json' } |
        Copy-Item -Destination $moHinh
    # Best TabPFN cần checkpoint v2 (44 MB) chạy offline; ứng dụng tự nhận tệp này trong mo_hinh\.
    $canTabpfn = Get-ChildItem -LiteralPath $best -Filter 'best_*.json' -File |
        Where-Object { (Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8 | ConvertFrom-Json).cau_hinh.mo_hinh -eq 'tabpfn' }
    if ($canTabpfn) {
        $ckpt = & $python -X utf8 -c "from ml.mo_hinh_moi import chuan_bi_tabpfn; print(chuan_bi_tabpfn())"
        if ($LASTEXITCODE -ne 0) { throw 'Không chuẩn bị được checkpoint TabPFN v2.' }
        Copy-Item -LiteralPath $ckpt.Trim() -Destination (Join-Path $moHinh 'tabpfn-v2-regressor.ckpt')
    }

    # Hướng dẫn sử dụng app để ngoài repo: <project>\tutorials\ (chạy từ Code/)
    $huongDan = '..\tutorials\HUONG_DAN_SU_DUNG.md'
    if (Test-Path -LiteralPath $huongDan -PathType Leaf) {
        Copy-Item -LiteralPath $huongDan -Destination $dist
    }
    # Compress-Archive (PowerShell 5.1) nạp từng tệp vào bộ nhớ, rất chậm/dễ treo với thư mục torch ~700 MB;
    # ZipFile của .NET nén theo luồng và ổn định hơn.
    $zip = Join-Path (Get-Location) 'dist\GCD-Predict_win64.zip'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force }
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        (Resolve-Path -LiteralPath $dist).Path, $zip,
        [System.IO.Compression.CompressionLevel]::Optimal, $true)
    $zip_mb = [math]::Round((Get-Item -LiteralPath $zip).Length / 1MB, 1)
    Write-Host "Đã tạo $zip ($zip_mb MB)"
} finally {
    Pop-Location
}
