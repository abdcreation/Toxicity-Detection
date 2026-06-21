# PowerShell script to render flowchart
# Usage: .\scripts\render_flowchart.ps1
#  - tries to run Graphviz `dot` to create PNG
#  - if `dot` isn't present, prints instructions and falls back to a text-image generator

$dotPath = Get-Command dot -ErrorAction SilentlyContinue
if ($dotPath -ne $null) {
    Write-Host "Found Graphviz => rendering PNG..."
    dot -Tpng docs/flowchart.dot -o docs/flowchart.png
    Write-Host "Rendered docs/flowchart.png"
} else {
    Write-Warning "Graphviz not found on PATH."
    Write-Host "You can install Graphviz on Windows with one of the following commands (requires admin):"
    Write-Host "  choco install graphviz -y              # if you have Chocolatey"
    Write-Host "  winget install -e --id Graphviz.Graphviz # if you have winget"
    Write-Host "After installing, re-run this script."

    Write-Host "If you don't want to install Graphviz, use the Python fallback to generate a simple textual PNG (not a full DOT rendering):"
    Write-Host "  python scripts/generate_flowchart_text_image.py"
}
