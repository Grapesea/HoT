<#
.SYNOPSIS
  安全拉取：先备份 harness/，再拉取远端，按提交时间列出所有分支及其改动的目录，
  并推荐该目录下最新的分支；可选自动合并。

.DESCRIPTION
  为什么需要这个脚本：
    1. harness/ 目前是未跟踪目录，任何合并前都应该先备份；
    2. 仓库里 verifier/ 有一份未跟踪副本（早期导出），合并时会被 git 拒绝覆盖，需要先清理；
    3. 组员可能把更新推在多个分支上，需要按提交时间选区最新版本。

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File harness/tools/pull_update.ps1                 # 备份 + fetch + 报告（不合并）
  powershell -ExecutionPolicy Bypass -File harness/tools/pull_update.ps1 -BackupOnly     # 只备份
  powershell -ExecutionPolicy Bypass -File harness/tools/pull_update.ps1 -Merge origin/verifier,origin/ircot
#>
param(
    [string[]]$Merge = @(),
    [switch]$BackupOnly,
    [switch]$SkipBackup
)

$ErrorActionPreference = 'Stop'
$root = Resolve-Path (Join-Path $PSScriptRoot '..\..')
Push-Location $root
try {
    # ---------- 1. 备份 ----------
    if (-not $SkipBackup) {
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        $dir = Join-Path $root '_backup'
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        $zip = Join-Path $dir "harness-$stamp.zip"
        Compress-Archive -Path (Join-Path $root 'harness') -DestinationPath $zip -Force
        $mb = [math]::Round((Get-Item $zip).Length / 1MB, 2)
        Write-Host "[备份] harness/ -> $zip ($mb MB)" -ForegroundColor Green
    }
    if ($BackupOnly) { return }

    # ---------- 2. 拉取 ----------
    Write-Host "[拉取] git fetch --all --prune" -ForegroundColor Cyan
    git fetch --all --prune
    if ($LASTEXITCODE -ne 0) { throw "git fetch 失败：检查网络或凭据（git remote -v）" }

    # ---------- 3. 报告 ----------
    $rows = foreach ($line in (git for-each-ref --sort=-committerdate refs/remotes/origin `
            --format='%(committerdate:short)|%(refname:short)|%(authorname)|%(subject)')) {
        $date, $name, $author, $subject = $line -split '\|', 4
        $files = @(git diff --name-only "main...$name" 2>$null)
        [pscustomobject]@{ Date = $date; Name = $name; Author = $author; Subject = $subject; Files = $files }
    }

    Write-Host "`n远端分支（按提交时间倒序）：" -ForegroundColor Cyan
    foreach ($row in $rows) {
        $area = @()
        if ($row.Files -match '^self-consistency/') { $area += 'SC' }
        if ($row.Files -match '^verifier/') { $area += 'verifier' }
        $others = $row.Files | Where-Object {
            $_ -notmatch '^(self-consistency|verifier|Multi-Agent-Debate)/' } |
            ForEach-Object { ($_ -split '/')[0] } | Sort-Object -Unique
        if ($others) { $area += ('新增:' + ($others -join ',')) }
        $tag = if ($area) { ' [' + ($area -join ' + ') + ']' } else { '' }
        '{0}  {1,-40} {2,-10} {3}{4}' -f $row.Date, $row.Name, $row.Author, $row.Subject, $tag
    }

    Write-Host "`n推荐合并的分支（每个目录取提交时间最新的一条）：" -ForegroundColor Yellow
    foreach ($area in @('self-consistency', 'verifier')) {
        $label = if ($area -eq 'self-consistency') { 'SC         ' } else { 'verifier   ' }
        $candidate = $rows | Where-Object {
            $_.Name -notin @('origin/main', 'origin/HEAD') -and $_.Files -match "^$([regex]::Escape($area))/"
        } | Sort-Object Date -Descending | Select-Object -First 1
        if ($candidate) {
            "  {0} -> {1}  ({2}, {3} 个文件)" -f $label, $candidate.Name, $candidate.Date, $candidate.Files.Count
        } else {
            "  {0} -> 远端没有改动该目录的分支" -f $label
        }
    }

    # ---------- 4. 合并（可选） ----------
    foreach ($target in $Merge) {
        $tracked = @(git ls-files -- verifier)
        if ($tracked.Count -eq 0 -and (Test-Path (Join-Path $root 'verifier'))) {
            Write-Host "[清理] 删除未跟踪的 verifier/ 副本（内容在远端分支里）" -ForegroundColor DarkYellow
            Remove-Item -Recurse -Force (Join-Path $root 'verifier')
        }
        Write-Host "[合并] $target" -ForegroundColor Yellow
        git merge --no-edit $target
        if ($LASTEXITCODE -ne 0) { throw "合并 $target 失败：解决冲突后重试" }
    }

    if ($Merge.Count -gt 0) {
        Write-Host "`n合并后的历史：" -ForegroundColor Cyan
        git --no-pager log --oneline --graph --decorate -10
        Write-Host "`n下一步：" -ForegroundColor Cyan
        Write-Host "  python -m unittest discover -s harness/tests -t ."
        Write-Host "  python -m harness run --policy harness/configs/p1_sc_candidates.json"
    } else {
        Write-Host "`n确认无误后执行（示例）：" -ForegroundColor Cyan
        Write-Host "  powershell -ExecutionPolicy Bypass -File harness/tools/pull_update.ps1 -SkipBackup -Merge origin/<分支名>"
    }
}
finally {
    Pop-Location
}
