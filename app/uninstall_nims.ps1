# NIMS Neuro uninstaller: a window with a checkbox for everything install_nims.bat and NIMS Neuro put on this PC.
# Started by uninstall_nims.bat (from a copy in %TEMP%: this file is removed too). Uses only what Windows has, because
# the Python of NIMS Neuro is one of the things to remove.
#
# Rules: nothing is removed without a tick and a confirmation. Things the user made, and things other programs may
# use, start unticked. Program files are removed by name (never the whole folder) and go to the Recycle Bin; a
# folder with code of its own (a development copy) is left alone.
#
#   -List            print what was found (JSON) and do nothing      \  for the tests (dev/tests/framework/test_uninstall.py),
#   -Remove a,b      remove these without a window or a question     /  which also give their own folders
param(
    [string]$HomeDir = $env:NIMS_UNINSTALL_HOME,
    [string]$EnvName = $(if ($env:NIMS_ENV) { $env:NIMS_ENV } else { 'nimsneuro' }),
    [string]$Desktop = [Environment]::GetFolderPath('Desktop'),
    [string]$DataDir = (Join-Path $env:LOCALAPPDATA 'NIMS Neuro'),
    [string]$PipCache = (Join-Path $env:LOCALAPPDATA 'pip\cache'),
    [string]$TempDir = $env:TEMP,
    [string]$RegKey = 'HKCU:\Software\NIMS Neuro',
    [string]$CondaBat = '',
    [switch]$NoConda,
    [switch]$NoRecycle,
    [switch]$List,
    [string]$Remove = ''
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms, System.Drawing, Microsoft.VisualBasic
$HomeDir = $HomeDir.TrimEnd('\')
$env:PYTHONUTF8 = '1'

# What NIMS Neuro consists of (a test compares this with the repository). Everything else in the folder is the user's.
$ProgramNames = @('app\nims', 'app\nims_neuro.egg-info', 'app\examples\README.md', 'app\examples\Demo - all features',
                  'app\.gitignore', 'app\pyproject.toml', 'app\requirements-lock.txt', 'app\old_layout.py', 'app\release.json',
                  'app\uninstall_nims.ps1', 'app\VERSION.txt', 'docs\README.md', 'docs\MANUAL_ko.md', 'docs\SETUP.md',
                  '.git', 'install_nims.bat', 'run_nims.bat', 'update_nims.bat', 'uninstall_nims.bat')

# files of $DataDir that go with 'Settings'
$SettingFiles = @('approved_code.json', 'block_defaults.json')

# --- helpers --------------------------------------------------------------------------------------------------
function Invoke-Program([string]$File, [string]$Arguments) {
    # Run a console program without a window; the uninstaller's own window stays alive meanwhile.
    $si = New-Object System.Diagnostics.ProcessStartInfo $File, $Arguments
    $si.UseShellExecute = $false
    $si.CreateNoWindow = $true
    $si.RedirectStandardOutput = $true
    $si.RedirectStandardError = $true
    $si.StandardOutputEncoding = [Text.Encoding]::UTF8
    $si.WorkingDirectory = $env:SystemRoot
    $p = [System.Diagnostics.Process]::Start($si)
    $out = $p.StandardOutput.ReadToEndAsync()
    $err = $p.StandardError.ReadToEndAsync()
    while (-not $p.WaitForExit(50)) { [System.Windows.Forms.Application]::DoEvents() }
    [pscustomobject]@{ Code = $p.ExitCode; Out = $out.Result.Trim(); Err = $err.Result.Trim() }
}

function Invoke-Conda([string]$Bat, [string]$Arguments) {
    Invoke-Program $env:ComSpec "/d /s /c `"`"$Bat`" $Arguments`""
}

function Test-SamePath([string]$A, [string]$B) {
    if (-not $A -or -not $B) { return $false }
    [IO.Path]::GetFullPath($A).TrimEnd('\') -ieq [IO.Path]::GetFullPath($B).TrimEnd('\')
}

function Test-Inside([string]$Path, [string]$Folder) {
    $Path -and $Folder -and $Path.StartsWith($Folder.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)
}

function Remove-ToBin([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    if ($NoRecycle) { Remove-Folder $Path; return }
    $fs = [Microsoft.VisualBasic.FileIO.FileSystem]
    if (Test-Path -LiteralPath $Path -PathType Container) { $fs::DeleteDirectory($Path, 'OnlyErrorDialogs', 'SendToRecycleBin') }
    else { $fs::DeleteFile($Path, 'OnlyErrorDialogs', 'SendToRecycleBin') }
    if (Test-Path -LiteralPath $Path) { throw "could not remove $Path" }
}

function Remove-Folder([string]$Path) {
    # rd does not walk into folders that are links to somewhere else
    if (Test-Path -LiteralPath $Path -PathType Container) { [void](Invoke-Program $env:ComSpec "/d /s /c `"rd /s /q `"$Path`"`"") }
    elseif (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path -Force }
    if (Test-Path -LiteralPath $Path) { throw "could not remove $Path (a program may still use it)" }
}

function Remove-IfEmpty([string]$Path) {
    if ((Test-Path -LiteralPath $Path -PathType Container) -and -not (Get-ChildItem -LiteralPath $Path -Force | Select-Object -First 1)) {
        Remove-Item -LiteralPath $Path -Force
    }
}

function Test-HasFiles([string]$Path) {
    (Test-Path -LiteralPath $Path) -and [bool](Get-ChildItem -LiteralPath $Path -Recurse -Force -File | Select-Object -First 1)
}

# --- what is there --------------------------------------------------------------------------------------------
function Find-Conda {
    # the same search as install_nims.bat and run_nims.bat
    if ($NoConda) { return $null }
    if ($CondaBat) { return $CondaBat }
    foreach ($base in $env:USERPROFILE, $env:LOCALAPPDATA, $env:ProgramData, 'C:') {
        foreach ($name in 'miniforge3', 'miniconda3', 'anaconda3') {
            $bat = "$base\$name\condabin\conda.bat"
            if (Test-Path -LiteralPath $bat) { return $bat }
        }
    }
    $cmd = Get-Command conda.bat -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
}

function Get-CondaInfo {
    $bat = Find-Conda
    if (-not $bat) { return $null }
    $r = Invoke-Conda $bat 'info --json'
    if ($r.Code -ne 0) { return $null }
    $j = $r.Out | ConvertFrom-Json
    $nims = $j.envs_dirs | ForEach-Object { Join-Path $_ $EnvName } |
        Where-Object { Test-Path -LiteralPath (Join-Path $_ 'conda-meta') } | Select-Object -First 1
    [pscustomobject]@{
        Bat = $bat; Root = $j.root_prefix; Env = $nims
        Others = @($j.envs | Where-Object { -not (Test-SamePath $_ $j.root_prefix) -and -not (Test-SamePath $_ $nims) })
    }
}

function Get-EnvHome([string]$EnvPath) {
    # the NimsNeuro folder this environment runs
    $py = Join-Path $EnvPath 'python.exe'
    if (-not (Test-Path -LiteralPath $py)) { return '' }
    $r = Invoke-Program $py ('-I -c "import os, sys, nims; sys.stdout.buffer.write(os.path.dirname(os.path.dirname(os.path.dirname(' +
                             'os.path.abspath(nims.__file__)))).encode(''utf-8''))"')
    if ($r.Code -eq 0) { $r.Out } else { '' }
}

function Get-ProgramFiles {
    @($ProgramNames | Where-Object { Test-Path -LiteralPath (Join-Path $HomeDir $_) })
}

function Get-OwnCode {
    # why the program files must stay: the folder holds code that is nowhere else ('' = it does not)
    if (-not (Test-Path -LiteralPath (Join-Path $HomeDir '.git'))) { return '' }
    if (-not (Get-Command git.exe -ErrorAction SilentlyContinue)) { return 'git was not found, so it is not known whether you changed code here' }
    $git = "-c core.quotepath=off -C `"$HomeDir`""
    $branch = Invoke-Program 'git.exe' "$git rev-parse --abbrev-ref HEAD"
    if ($branch.Code -ne 0) { return 'git could not read this folder' }
    if ($branch.Out -ne 'main') { return "this is a development copy (branch $($branch.Out))" }
    $paths = (Get-ProgramFiles | Where-Object { $_ -ne '.git' } | ForEach-Object { "`"$_`"" }) -join ' '
    $changed = Invoke-Program 'git.exe' "$git status --porcelain -- $paths"
    if ($changed.Code -ne 0 -or $changed.Out) { return 'code in this folder was changed by hand' }
    $own = Invoke-Program 'git.exe' "$git log --branches --not --remotes --oneline"
    $stash = Invoke-Program 'git.exe' "$git stash list"
    if ($own.Code -ne 0 -or $own.Out -or $stash.Out) { return 'this folder has commits that are not on GitHub' }
    ''
}

function New-Item2([string]$Id, [string]$Title, [string]$Note, [bool]$Ticked, [bool]$Allowed = $true) {
    [pscustomobject]@{ Id = $Id; Title = $Title; Note = $Note; Ticked = $Ticked; Allowed = $Allowed }
}

function Get-Items {
    $script:Conda = Get-CondaInfo
    $envHome = if ($Conda -and $Conda.Env) { Get-EnvHome $Conda.Env } else { '' }
    $script:OtherHome = if ($envHome -and (Test-Path -LiteralPath $envHome) -and -not (Test-SamePath $envHome $HomeDir)) { $envHome } else { '' }
    $mine = -not $OtherHome

    if ($Conda -and $Conda.Env) {
        $note = "$($Conda.Env)  -  Python and all libraries of NIMS Neuro (a few GB)"
        if ($OtherHome) { $note = "$($Conda.Env)  -  used by the NIMS Neuro in $OtherHome, which stops working without it" }
        New-Item2 'env' "Python environment `"$EnvName`"" $note $mine
    }
    $link = Join-Path $Desktop 'NimsNeuro.lnk'
    if (Test-Path -LiteralPath $link) {
        $target = (New-Object -ComObject WScript.Shell).CreateShortcut($link).TargetPath
        if (Test-SamePath $target (Join-Path $HomeDir 'run_nims.bat')) { New-Item2 'shortcut' 'Desktop shortcut' $link $true }
    }
    if ((Test-Path -LiteralPath (Join-Path $HomeDir 'run_nims.bat')) -and (Test-Path -LiteralPath (Join-Path $HomeDir 'app\nims\__init__.py'))) {
        $why = Get-OwnCode
        if ($why) { New-Item2 'files' 'NIMS Neuro program files' "$HomeDir  -  cannot be removed here: $why" $false $false }
        else {
            New-Item2 'files' 'NIMS Neuro program files' ("$HomeDir  -  to the Recycle Bin (if the drive has one). " +
                      'Your own files in this folder stay.') $mine
        }
    }
    if (Get-TempFiles) { New-Item2 'temp' 'Temporary files' "Left by the installer, the updater and NIMS Neuro in $TempDir" $true }
    $settings = (Test-Path -LiteralPath $RegKey) -or ($SettingFiles | Where-Object { Test-Path -LiteralPath (Join-Path $DataDir $_) })
    if ($settings) { New-Item2 'settings' 'Settings' 'Your default block settings, figure style, cache size, last folder, approved modules' $false }
    if ((Test-HasFiles (Join-Path $DataDir 'modules')) -or (Test-HasFiles (Join-Path $DataDir 'channel maps'))) {
        New-Item2 'library' 'Your own modules and channel maps' "$DataDir  -  made or saved by you; to the Recycle Bin" $false
    }
    if (Test-HasFiles (Join-Path $DataDir 'autosave')) {
        New-Item2 'autosave' 'Recovery copies of unsaved work' "$DataDir\autosave  -  to the Recycle Bin" $false
    }
    if (Test-HasFiles $PipCache) {
        New-Item2 'pipcache' 'Downloaded Python packages (pip cache)' "$PipCache  -  shared with other Python programs, which download again what they need" $false
    }
    if ($Conda) {
        $exe = Get-CondaUninstaller
        $name = Split-Path $Conda.Root -Leaf
        $note = "$($Conda.Root)  -  opens its own uninstaller"
        if ($Conda.Others) { $note += ". OTHER PROGRAMS USE IT: the environments $(Get-OtherNames) stop working" }
        if ($exe) { New-Item2 'conda' "$name (Python manager)" $note $false }
        else { New-Item2 'conda' "$name (Python manager)" "$($Conda.Root)  -  has no uninstaller; remove it in Windows Settings > Apps" $false $false }
    }
}

function Get-OtherNames { ($Conda.Others | ForEach-Object { Split-Path $_ -Leaf }) -join ', ' }

function Get-CondaUninstaller {
    Get-ChildItem -LiteralPath $Conda.Root -Filter 'Uninstall-*.exe' -File | Select-Object -First 1 -ExpandProperty FullName
}

function Get-TempFiles {
    @('Miniforge3-Windows-x86_64.exe', 'nims_update_run.bat', 'nims_update', 'nims_old_home.txt', 'nims_cache' |
        ForEach-Object { Join-Path $TempDir $_ } | Where-Object { Test-Path -LiteralPath $_ })
}

function Get-Running([string[]]$Ids) {
    # NIMS Neuro itself (it uses its settings, recovery copies and temporary files), or another program using conda
    $folders = @()
    if ($Conda -and $Conda.Env) { $folders += $Conda.Env }
    if ($Conda -and $Ids -contains 'conda') { $folders += $Conda.Root; $folders += $Conda.Others }
    @(Get-CimInstance Win32_Process | Where-Object { $p = $_.ExecutablePath; $folders | Where-Object { Test-Inside $p $_ } })
}

# --- removing ------------------------------------------------------------------------------------------------
function Remove-One([string]$Id) {
    switch ($Id) {
        'shortcut' { Remove-Item -LiteralPath (Join-Path $Desktop 'NimsNeuro.lnk') -Force }
        'env' {
            # conda-forge only, as in install_nims.bat: Miniconda refuses anything else (also "conda env remove")
            # until its terms of service are accepted
            [void](Invoke-Conda $Conda.Bat "remove -p `"$($Conda.Env)`" --all -y --offline --override-channels -c conda-forge")
            Remove-Folder $Conda.Env      # what conda left behind
        }
        'temp' { Get-TempFiles | ForEach-Object { Remove-Folder $_ } }
        'pipcache' { Remove-Folder $PipCache }
        'settings' {
            if (Test-Path -LiteralPath $RegKey) { Remove-Item -LiteralPath $RegKey -Recurse -Force }
            foreach ($name in $SettingFiles) {
                $f = Join-Path $DataDir $name
                if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force }
            }
        }
        'library' { 'modules', 'channel maps' | ForEach-Object { Remove-ToBin (Join-Path $DataDir $_) } }
        'autosave' { Remove-ToBin (Join-Path $DataDir 'autosave') }
        'files' {
            Get-ProgramFiles | ForEach-Object { Remove-ToBin (Join-Path $HomeDir $_) }
            'app\examples', 'app', 'docs' | ForEach-Object { Remove-IfEmpty (Join-Path $HomeDir $_) }
            Remove-IfEmpty $HomeDir
        }
        'conda' { Start-Process -FilePath (Get-CondaUninstaller) }
    }
}

# the program files (this uninstaller among them) go only when all before went well; conda's own uninstaller is last
$Order = 'shortcut', 'env', 'temp', 'pipcache', 'settings', 'library', 'autosave', 'files', 'conda'

function Remove-Items($Items, [string[]]$Ids, [scriptblock]$Say) {
    $lines = @()
    $failed = $false
    foreach ($id in $Order) {
        $item = $Items | Where-Object { $_.Id -eq $id -and $_.Allowed }
        if (-not $item -or $Ids -notcontains $id) { continue }
        if ($failed -and $id -in 'files', 'conda') { $lines += "NOT REMOVED  $($item.Title): something before it failed; run this again"; continue }
        & $Say $item.Title
        try {
            Remove-One $id
            $lines += $(if ($id -eq 'conda') { "Started the uninstaller of  $($item.Title)" } else { "Removed  $($item.Title)" })
        } catch {
            $failed = $true
            $lines += "NOT REMOVED  $($item.Title): $($_.Exception.Message)"
        }
    }
    Remove-IfEmpty $DataDir
    if ((Test-Path -LiteralPath $HomeDir) -and $Ids -contains 'files') {
        $left = @(Get-ChildItem -LiteralPath $HomeDir -Force | Select-Object -ExpandProperty Name)
        if ($left) { $lines += "Still in $HomeDir (not part of NIMS Neuro, or not removed):  $($left -join ', ')" }
    }
    $lines
}

# --- without a window (tests) --------------------------------------------------------------------------------
if ($List -or $Remove) {
    [Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
    $items = @(Get-Items)
    if ($List) { ConvertTo-Json -InputObject $items -Compress; exit 0 }
    $ids = $Remove -split ','
    if (Get-Running $ids) { 'RUNNING'; exit 2 }
    Remove-Items $items $ids { }
    exit 0
}

# --- the window ----------------------------------------------------------------------------------------------
$Title = 'Uninstall NIMS Neuro'
function Show-Message([string]$Text, [string]$Buttons = 'OK', [string]$Icon = 'Information', [string]$Default = 'Button1') {
    [System.Windows.Forms.MessageBox]::Show($form, $Text, $Title, $Buttons, $Icon, $Default)
}

$form = New-Object System.Windows.Forms.Form
$form.Text = $Title
$form.ClientSize = New-Object System.Drawing.Size 760, 700
$form.MinimumSize = New-Object System.Drawing.Size 560, 420
$form.StartPosition = 'CenterScreen'
$form.Font = New-Object System.Drawing.Font 'Segoe UI', 9.5
$form.BackColor = [System.Drawing.Color]::White

$head = New-Object System.Windows.Forms.Label
$head.Dock = 'Top'; $head.Height = 46; $head.Padding = New-Object System.Windows.Forms.Padding 16, 12, 16, 4
$head.UseMnemonic = $false
$head.Text = 'Looking at what is installed...'

$panel = New-Object System.Windows.Forms.FlowLayoutPanel
$panel.Dock = 'Fill'; $panel.FlowDirection = 'TopDown'; $panel.WrapContents = $false; $panel.AutoScroll = $true
$panel.Padding = New-Object System.Windows.Forms.Padding 16, 4, 16, 4

$foot = New-Object System.Windows.Forms.FlowLayoutPanel
$foot.Dock = 'Bottom'; $foot.Height = 56; $foot.FlowDirection = 'RightToLeft'
$foot.Padding = New-Object System.Windows.Forms.Padding 12, 10, 12, 8
$close = New-Object System.Windows.Forms.Button
$close.Text = 'Cancel'; $close.Size = New-Object System.Drawing.Size 110, 32
$go = New-Object System.Windows.Forms.Button
$go.Text = 'Remove selected'; $go.Size = New-Object System.Drawing.Size 150, 32; $go.Enabled = $false
$foot.Controls.AddRange(@($close, $go))
$form.Controls.AddRange(@($panel, $head, $foot))
$form.CancelButton = $close

$script:Items = @()
$script:Boxes = @{}
$script:Working = $true
$close.Add_Click({ $form.Close() })
$form.Add_FormClosing({ param($s, $e) if ($script:Working) { $e.Cancel = $true } })

function Add-Text([string]$Text, [int]$Indent = 0, $Color = [System.Drawing.Color]::DimGray) {
    $l = New-Object System.Windows.Forms.Label
    $l.AutoSize = $true; $l.UseMnemonic = $false; $l.Text = $Text; $l.ForeColor = $Color
    $l.MaximumSize = New-Object System.Drawing.Size ($panel.ClientSize.Width - 60 - $Indent), 0
    $l.Margin = New-Object System.Windows.Forms.Padding $Indent, 0, 0, 12
    $panel.Controls.Add($l)
}

function Update-Button { $go.Enabled = [bool]($Boxes.Values | Where-Object { $_.Checked }) }

$form.Add_Shown({
    try {
        $form.Refresh()
        $script:Items = @(Get-Items)
        $script:Working = $false
        if (-not $Items) { $head.Text = 'Nothing of NIMS Neuro was found on this PC.'; $close.Text = 'Close'; return }
        $head.Text = 'Tick what to remove. Your projects and recordings in other folders are never touched.'
        if ($OtherHome) { $head.Height = 68; $head.Text = "NIMS Neuro on this PC runs from $OtherHome, not from this folder ($HomeDir). To remove that one, run uninstall_nims.bat there." }
        foreach ($i in $Items) {
            $b = New-Object System.Windows.Forms.CheckBox
            $b.AutoSize = $true; $b.UseMnemonic = $false; $b.Text = $i.Title
            $b.Font = New-Object System.Drawing.Font $form.Font, ([System.Drawing.FontStyle]::Bold)
            $b.Margin = New-Object System.Windows.Forms.Padding 0, 0, 0, 0
            $b.Checked = $i.Ticked; $b.Enabled = $i.Allowed
            $b.Add_CheckedChanged({ Update-Button })
            $Boxes[$i.Id] = $b
            $panel.Controls.Add($b)
            Add-Text $i.Note 20
        }
        Update-Button
    } catch {
        $script:Working = $false
        [void](Show-Message "Could not find out what is installed:`n$($_.Exception.Message)" 'OK' 'Error')
        $form.Close()
    }
})

$go.Add_Click({
    try {
        $ids = @($Items | Where-Object { $Boxes[$_.Id].Checked } | ForEach-Object { $_.Id })
        $running = Get-Running $ids
        if ($running) {
            $names = ($running | Select-Object -ExpandProperty Name -Unique) -join ', '
            [void](Show-Message "NIMS Neuro (or another program using the same Python) is still running: $names.`n`nSave your work, close it, and press Remove selected again." 'OK' 'Warning')
            return
        }
        $text = "Remove these?`n`n" + (($Items | Where-Object { $ids -contains $_.Id } | ForEach-Object { "  -  $($_.Title)" }) -join "`n")
        if ($ids -contains 'conda' -and $Conda.Others) {
            $text += "`n`nWARNING: without $(Split-Path $Conda.Root -Leaf), these environments of other programs stop working or are deleted:`n  $(Get-OtherNames)"
        }
        if ((Show-Message $text 'YesNo' 'Warning' 'Button2') -ne 'Yes') { return }
        $script:Working = $true
        $go.Enabled = $false; $close.Enabled = $false; $panel.Enabled = $false; $form.UseWaitCursor = $true
        $lines = Remove-Items $Items $ids { param($t) $head.Text = "Removing: $t ...  (this can take a few minutes)"; $form.Refresh() }
        $panel.Controls.Clear()
        $panel.Enabled = $true
        foreach ($l in $lines) { Add-Text $l 0 $(if ($l -like 'NOT*') { [System.Drawing.Color]::Firebrick } else { [System.Drawing.Color]::Black }) }
        $head.Text = $(if ($lines -like 'NOT*') { 'Finished, but not everything could be removed.' } else { 'Done.' })
    } catch {
        [void](Show-Message "Stopped by an error:`n$($_.Exception.Message)" 'OK' 'Error')
    } finally {
        if ($script:Working) {
            $script:Working = $false
            $form.UseWaitCursor = $false
            $go.Visible = $false; $close.Text = 'Close'; $close.Enabled = $true
        }
    }
})
[void]$form.ShowDialog()
if ((Split-Path $PSCommandPath -Leaf) -eq 'nims_uninstall.ps1') { Remove-Item -LiteralPath $PSCommandPath }   # the copy in %TEMP%
