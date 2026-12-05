# Запускайте этот файл в текущем PowerShell через: . .\scripts\activate_msvc.ps1
$vsDevCmd = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat'
if (-not (Test-Path $vsDevCmd)) {
    throw "Не найден VsDevCmd.bat: $vsDevCmd. Проверьте путь установки Visual Studio Build Tools 2022."
}
$lines = & cmd.exe /s /c "`"$vsDevCmd`" -arch=x64 -host_arch=x64 && set"
if ($LASTEXITCODE -ne 0) {
    throw 'Не удалось активировать окружение MSVC.'
}
foreach ($line in $lines) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
    }
}
Write-Host 'Окружение MSVC x64 активировано для текущего PowerShell.' -ForegroundColor Green
