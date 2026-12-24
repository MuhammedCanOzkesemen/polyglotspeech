# Opens recorder.html at http://localhost:8765/, so that the browser can remember the permission for the microphones
# and show all of them. Serves only this one page, only to this computer. Ctrl+C or closing the window stops it.
param([switch]$NoBrowser)

$ErrorActionPreference = "Stop"
$address = "http://localhost:8765/"
$page = [System.IO.File]::ReadAllBytes((Join-Path $PSScriptRoot "recorder.html"))
$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add($address)
try { $listener.Start() }
catch { Write-Host "Port 8765 is in use. Is the recorder already open in another window?"; exit 1 }

Write-Host "The recorder is at $address (Chrome or Edge). Keep this window open while you record."
if (-not $NoBrowser) { Start-Process $address }
try {
    while ($true) {
        $next = $listener.GetContextAsync()
        while (-not $next.Wait(300)) { }  # short waits, so that Ctrl+C works
        $response = $next.Result.Response
        try {
            if ($next.Result.Request.RawUrl -eq "/") {
                $response.ContentType = "text/html; charset=utf-8"
                $response.Headers.Add("Cache-Control", "no-store")
                $response.OutputStream.Write($page, 0, $page.Length)
            }
            else { $response.StatusCode = 404 }
            $response.Close()
        }
        catch { Write-Verbose "The browser closed the connection." }
    }
}
finally { $listener.Close() }
