# SpinePSD setup for Windows: Python 3.13 (if missing) + environment + packages.
# Start it by double-clicking install_windows.bat. Add -Render to also install the
# optional 3D-render packages. No administrator rights needed (installs for this user only).
param([switch]$Render)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Want = "3.13"
$Fallback = "3.13.17"         # python.org version, used if winget is missing or fails

function Find-Python {
    $c = @(
        "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
        "$env:ProgramFiles\Python313\python.exe"
    )
    foreach ($p in $c) { if (Test-Path $p) { return $p } }
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        $exe = & py "-$Want" -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() }
    }
    return $null
}

Write-Host "== SpinePSD setup ==" -ForegroundColor Cyan
if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") {
    Write-Host "Note: this is an ARM64 PC. Some packages may not have ARM64 builds." -ForegroundColor Yellow
}

# 1. Python
$Python = Find-Python
if ($Python) {
    Write-Host "Python $Want found: $Python"
} else {
    Write-Host "Python $Want not found; installing it for this user..."
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        & winget install --id "Python.Python.$Want" -e --scope user --silent `
            --accept-package-agreements --accept-source-agreements
        $Python = Find-Python
    }
    if (-not $Python) {
        # no winget, or winget did nothing (e.g. it still lists a Python that was removed by hand)
        if ($winget) { Write-Host "winget did not install Python; downloading it from python.org instead..." }
        $url = "https://www.python.org/ftp/python/$Fallback/python-$Fallback-amd64.exe"
        $exe = Join-Path $env:TEMP "python-$Fallback-amd64.exe"
        Write-Host "Downloading $url"
        Invoke-WebRequest -Uri $url -OutFile $exe -UseBasicParsing
        Start-Process -FilePath $exe -Wait -ArgumentList `
            "/quiet", "InstallAllUsers=0", "Include_launcher=1", "PrependPath=0", "Include_test=0"
        Remove-Item $exe -ErrorAction SilentlyContinue
    }
    $Python = Find-Python
    if (-not $Python) {
        Write-Host "Python could not be installed automatically." -ForegroundColor Red
        Write-Host "Install Python $Want (64-bit) from https://www.python.org/downloads/windows/ and run this again."
        exit 1
    }
    Write-Host "Installed: $Python"
}

# 2. Environment (folder 'env' next to this script)
$EnvPy = Join-Path $Root "env\Scripts\python.exe"
if (-not (Test-Path $EnvPy)) {
    Write-Host "Creating the environment in .\env ..."
    & $Python -m venv env
    if ($LASTEXITCODE -ne 0) { Write-Host "Could not create the environment." -ForegroundColor Red; exit 1 }
} else {
    Write-Host "Environment .\env already exists; reusing it."
}

# 3. Packages
& $EnvPy -m pip install --upgrade pip
& $EnvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "Some packages failed to install (see the messages above)." -ForegroundColor Red
    exit 1
}
if ($Render) {
    & $EnvPy -m pip install -r requirements-render.txt
    if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
        Write-Host "3D movies also need ffmpeg on the PATH (e.g. 'winget install ffmpeg')." -ForegroundColor Yellow
    }
}

# 4. Check
$env:PYTHONUTF8 = "1"
& $EnvPy -c "import sys; sys.path.insert(0,'spinepsd'); import pipeline, segment_spines, measure_psd, summarize, curation, stack_io, gui; print('SpinePSD imports ok, Python', sys.version.split()[0])"
if ($LASTEXITCODE -ne 0) { Write-Host "Import check failed." -ForegroundColor Red; exit 1 }
Write-Host "Done. Start the GUI with run_gui.bat." -ForegroundColor Green
