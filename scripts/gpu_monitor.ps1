# Log GPU memory / power / temperature / clocks once per second to data\gpu_log_<time>.csv.
# nvidia-smi writes each sample as it is taken, so the log survives a crash up to the last second.
$root = Split-Path $PSScriptRoot -Parent
$log = Join-Path $root ("data\gpu_log_" + (Get-Date -Format yyyyMMdd-HHmmss) + ".csv")
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.gr,utilization.gpu --format=csv -l 1 -f $log
