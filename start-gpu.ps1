param(
    [ValidatePattern('^[a-zA-Z0-9_-]+$')] [string] $Name,
    [ValidateSet('1M','3M','12M')] [string] $Model = '12M',
    [int] $Tables = 4096,
    [int] $Seed = 100703,
    [int] $EvalSeed = 803738,
    [double] $Hours = 1,
    [ValidateRange(1,65535)] [int] $Port = 10005,
    [ValidatePattern('^\d{1,3}(\.\d{1,3}){3}/\d{2}$')] [string] $Interface,
    [ValidatePattern('^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$')] [string] $Hostname,
    [switch] $LoopbackOnly,
    [switch] $DashboardOnly,
    [switch] $NoGraphs
)
$ErrorActionPreference = 'Stop'
$settings = Join-Path $PSScriptRoot 'dashboard.local.json'
if (Test-Path -LiteralPath $settings) {
    $config = Get-Content -LiteralPath $settings -Raw | ConvertFrom-Json
    if (!$PSBoundParameters.ContainsKey('Port') -and $null -ne $config.Port) { $Port = $config.Port }
    if (!$LoopbackOnly) {
        if (!$Interface -and $config.Interface) { $Interface = $config.Interface }
        if (!$Hostname -and $config.Hostname) { $Hostname = $config.Hostname }
    }
}
if ($LoopbackOnly -and ($Interface -or $Hostname)) { throw 'Choose either loopback or a LAN interface.' }
if ($Hostname -and !$Interface) { throw 'A hostname requires a LAN interface.' }
if (!$Interface) {
    $listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    foreach ($listener in $listeners) {
        if ($listener.Port -eq $Port -and ![System.Net.IPAddress]::IsLoopback($listener.Address)) {
            throw "Port $Port already listens outside loopback. Restart that service or choose another port."
        }
    }
}
$logDir = Join-Path $PSScriptRoot 'runs\logs'
$null = New-Item -ItemType Directory -Force -Path $logDir
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'First install the project environment.' }
if ($Interface) {
    $address, $prefix = $Interface.Split('/')
    $local = Get-NetIPAddress -AddressFamily IPv4 -IPAddress $address -ErrorAction Stop
    if ($local.PrefixLength -notcontains [int]$prefix) { throw 'Use the subnet prefix of the local adapter.' }
    & $python -c 'import sys,serve; serve.lan_interface(sys.argv[1])' $Interface
    if ($LASTEXITCODE -ne 0) { throw 'Use a private LAN interface.' }
}
if (-not $DashboardOnly) {
    if (-not $Name -or $Name -in @('runs','STOP-GPU')) { throw 'Specify a new run name.' }
    if ($Hours -le 0 -or $Tables -lt 512 -or $Tables % 512) { throw 'Use positive hours and a table count divisible by 512.' }
    if (Test-Path -LiteralPath "$PSScriptRoot\runs\$Name") { throw 'The run already exists.' }
    if (Test-Path -LiteralPath "$PSScriptRoot\runs\STOP-GPU") { throw 'The global GPU stop request is present.' }
}
$existing = $null
try { $existing = Invoke-RestMethod "http://127.0.0.1:$Port/api/runs" -TimeoutSec 2 } catch {}
if ($null -eq $existing -or $null -eq $existing.summary) {
    $serverArgs = @('-u','serve.py','--overview','--port',"$Port")
    if ($Interface) { $serverArgs += @('--interface',$Interface,'--with-loopback') }
    if ($Hostname) { $serverArgs += @('--hostname',$Hostname) }
    $server = Start-Process -FilePath $python -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -PassThru -ArgumentList $serverArgs -RedirectStandardOutput "$logDir\overview-$Port.log" -RedirectStandardError "$logDir\overview-$Port.err.log"
    Write-Output "Dashboard PID $($server.Id)"
}
Write-Output "http://127.0.0.1:$Port/"
if ($Interface) {
    $url = "http://${address}:$Port/"
    $lan = $null
    for ($i=0; $i -lt 15 -and $null -eq $lan.summary; $i++) {
        try { $lan = Invoke-RestMethod "$($url)api/runs" -TimeoutSec 2 } catch { Start-Sleep -Milliseconds 250 }
    }
    if ($null -eq $lan.summary) { throw "For shared rooms restart the loopback dashboard with -Interface. Check runs/logs/overview-$Port.err.log." }
    $localView = Invoke-RestMethod "http://127.0.0.1:$Port/api/runs" -TimeoutSec 3
    if (!$lan.play -or $lan.play -ne $localView.play) { throw "Restart the Pinochle dashboard with -Interface so both addresses share one room service." }
    Write-Output $url
}
if ($DashboardOnly) { return }
$width = @{'1M'=512; '3M'=1024; '12M'=2240}[$Model]
$rate = @{'1M'=0.00012; '3M'=0.00008; '12M'=0.00005}[$Model]
$plan = @{
    dashboard=$true
    meld_guide=$true
    cuda_graphs=(-not $NoGraphs)
    seed=$Seed
    eval_seed=$EvalSeed
    tables=$Tables
    match_cap=64
    mini=8192
    groups=512
    final_groups=2048
    seconds=$Hours*3600
    interval=180
    checks=@(16,128)
    reserve=60
    variants=@(@{name=$Name; width=$width; lr=$rate; prior=3.1; bid_anchor=0.55})
}
$null = New-Item -ItemType Directory -Force -Path "$PSScriptRoot\runs"
$plan | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath "$PSScriptRoot\runs\$Name-plan.json" -Encoding ASCII
$proc = Start-Process -FilePath $python -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -PassThru -ArgumentList '-u','gpu_train.py',"runs/$Name-plan.json" -RedirectStandardOutput "$logDir\$Name-train.log" -RedirectStandardError "$logDir\$Name-train.err.log"
Write-Output "Trainer PID $($proc.Id)"
Write-Output "http://127.0.0.1:$Port/run?run=$Name"
