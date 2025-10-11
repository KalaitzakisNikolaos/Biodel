param(
    [switch]$SummaryOnly
)

Write-Host "Running pipeline..."
if ($SummaryOnly) {
    python .\run_reproduce.py --summary-only
} else {
    python .\run_reproduce.py
}
Write-Host "Done."
