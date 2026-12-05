$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Önce README.md içindeki Python ortamı kurulumunu tamamlayın.'
}
$selectionPath = Join-Path $PSScriptRoot 'runs\final\demo_selection.json'
if (-not (Test-Path -LiteralPath $selectionPath)) {
    throw 'Gerçek eğitimler ve doğrulama tabanlı demo seçimi henüz tamamlanmamış.'
}
$selection = Get-Content -LiteralPath $selectionPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($selection.selected_model -notin @('cnn', 'resnet18')) {
    throw 'Geçersiz model seçimi.'
}
$checkpoint = Join-Path $PSScriptRoot ('runs\final\' + $selection.selected_model + '\best.pt')
Write-Host ('Model: ' + $selection.selected_model + ' | Arayüz: http://127.0.0.1:7860')
& $projectPython -m vehicle_damage demo --checkpoint $checkpoint
exit $LASTEXITCODE
