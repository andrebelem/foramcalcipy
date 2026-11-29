<#
.SYNOPSIS
    ForamCalcipy Windows installer.

.DESCRIPTION
    Creates a local ".venv" virtual environment in the ForamCalcipy project
    root, installs ForamCalcipy together with the optional Streamlit
    frontend (the "app" extra), validates the installation, ensures the
    environmental data for the default (native) environment are installed
    (delegating to "python -m foramcalcipy install", which downloads the
    version-pinned GitHub Release assets and verifies size and SHA-256), and creates a Desktop shortcut ("ForamCalcipy.lnk") that
    launches the Streamlit frontend via launch_foramcalcipy.bat.

    This script is intended to be invoked by INSTALL_FORAMCALCIPY.bat, which
    passes a process-local execution-policy bypass on the command line. This
    script itself never changes the system-wide PowerShell execution policy.

    Scope: installation/launch ergonomics only. This script does not modify
    any scientific calculation, equation, dataset content, or test behavior.
    The only network operations it performs are pip package installation and
    the environmental-data download done by "python -m foramcalcipy install".
#>

$ErrorActionPreference = "Stop"

# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------

function Write-Section([string]$Text) {
    Write-Host ""
    Write-Host "=== $Text ===" -ForegroundColor Cyan
}

function Write-Ok([string]$Text) {
    Write-Host "  [OK]   $Text" -ForegroundColor Green
}

function Write-WarnMsg([string]$Text) {
    Write-Host "  [WARN] $Text" -ForegroundColor Yellow
}

function Write-ErrMsg([string]$Text) {
    Write-Host "  [ERROR] $Text" -ForegroundColor Red
}

function Fail([string]$Text) {
    Write-ErrMsg $Text
    Write-Host ""
    Write-Host "Installation failed." -ForegroundColor Red
    exit 1
}

# ----------------------------------------------------------------------------
# 1. Resolve the project root and sanity-check it
# ----------------------------------------------------------------------------

Write-Section "Locating the ForamCalcipy project"

$ProjectRoot = Split-Path -Path $PSScriptRoot -Parent
$PyprojectPath = Join-Path $ProjectRoot "pyproject.toml"

if (-not (Test-Path -LiteralPath $PyprojectPath)) {
    Fail ("Could not find 'pyproject.toml' under:`n    $ProjectRoot`n" +
          "Make sure the complete ForamCalcipy folder was extracted and that " +
          "this script was not moved out of its 'installer' subfolder.")
}

Write-Ok "Project root: $ProjectRoot"

# ----------------------------------------------------------------------------
# 2. Detect a usable Python 3.10+ installation
# ----------------------------------------------------------------------------

Write-Section "Checking for Python 3.10 or newer"

function Get-PythonVersion {
    <#
        Runs "<Exe> <ExtraArgs> -c <probe>" and returns a [version] object
        built directly from sys.version_info, or $null if the interpreter
        could not be run or its output could not be parsed. Never throws.
        This avoids relying on parsing the free-form "Python X.Y.Z" text
        printed by --version, which is not consistent across launchers.
    #>
    param(
        [string]$Exe,
        [string[]]$ExtraArgs = @()
    )
    try {
        $probe = "import sys; print(str(sys.version_info[0]) + '.' + str(sys.version_info[1]) + '.' + str(sys.version_info[2]))"
        $callArgs = $ExtraArgs + @("-c", $probe)
        $output = & $Exe @callArgs 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $output) {
            return $null
        }
        $versionText = ($output | Select-Object -Last 1).ToString().Trim()
        return [version]$versionText
    } catch {
        return $null
    }
}

$PythonExe = $null
$PythonArgs = @()
$PythonVersion = $null

$pyLauncher = Get-Command "py" -ErrorAction SilentlyContinue
if ($pyLauncher) {
    # Explicitly probe specific Python 3 releases through the launcher,
    # preferring the newest supported one, instead of blindly trusting
    # whatever "py" defaults to.
    foreach ($candidate in @("-3.13", "-3.12", "-3.11", "-3.10")) {
        $v = Get-PythonVersion -Exe "py" -ExtraArgs @($candidate)
        if ($v -and $v.Major -eq 3 -and $v.Minor -ge 10) {
            $PythonExe = "py"
            $PythonArgs = @($candidate)
            $PythonVersion = $v
            break
        }
    }
    if (-not $PythonExe) {
        # No exact version match above; fall back to the launcher's own
        # default Python 3 selection, but still verify it is >= 3.10.
        $v = Get-PythonVersion -Exe "py" -ExtraArgs @("-3")
        if ($v -and $v.Major -eq 3 -and $v.Minor -ge 10) {
            $PythonExe = "py"
            $PythonArgs = @("-3")
            $PythonVersion = $v
        }
    }
}

if (-not $PythonExe) {
    $pythonCmd = Get-Command "python" -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        $v = Get-PythonVersion -Exe "python" -ExtraArgs @()
        if ($v -and $v.Major -eq 3 -and $v.Minor -ge 10) {
            $PythonExe = "python"
            $PythonArgs = @()
            $PythonVersion = $v
        }
    }
}

if (-not $PythonExe) {
    Write-ErrMsg "No compatible Python installation was found."
    Write-Host ""
    Write-Host "ForamCalcipy requires Python 3.10 or newer, reachable either through"
    Write-Host "the Windows 'py' launcher or as 'python' on the command line."
    Write-Host ""
    Write-Host "Please install Python 3.10+ from https://www.python.org/downloads/"
    Write-Host "and make sure 'Add python.exe to PATH' (or the 'py' launcher) is"
    Write-Host "enabled during installation, then run this installer again."
    exit 1
}

$PythonCommandText = ("$PythonExe $($PythonArgs -join ' ')").Trim()
Write-Ok "Using '$PythonCommandText' (Python $PythonVersion)"

# ----------------------------------------------------------------------------
# 3. Create or reuse .venv
# ----------------------------------------------------------------------------

Write-Section "Setting up the virtual environment"

$VenvPath = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"

if (Test-Path -LiteralPath $VenvPath) {
    if (Test-Path -LiteralPath $VenvPython) {
        & $VenvPython -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) {
            Write-Ok "Reusing existing virtual environment: $VenvPath"
        } else {
            Fail ("An existing .venv was found at '$VenvPath' but its Python " +
                  "executable does not run correctly. This installer will not " +
                  "delete it automatically. Please remove or repair '$VenvPath' " +
                  "manually and run this installer again.")
        }
    } else {
        Fail ("A '.venv' folder already exists at '$VenvPath' but it does not " +
              "look like a valid virtual environment (missing Scripts\python.exe). " +
              "This installer will not delete it automatically. Please remove or " +
              "rename it manually and run this installer again.")
    }
} else {
    Write-Host "  Creating .venv ..."
    & $PythonExe @PythonArgs -m venv $VenvPath
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $VenvPython)) {
        Fail "Failed to create the virtual environment at '$VenvPath'."
    }
    Write-Ok "Created virtual environment: $VenvPath"
}

# ----------------------------------------------------------------------------
# 4. Upgrade pip
# ----------------------------------------------------------------------------

Write-Section "Upgrading pip"

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Fail "Failed to upgrade pip inside the virtual environment."
}
Write-Ok "pip upgraded"

# ----------------------------------------------------------------------------
# 5. Install ForamCalcipy + the optional Streamlit ("app") extra
# ----------------------------------------------------------------------------

Write-Section "Installing ForamCalcipy (library + optional Streamlit frontend)"

$InstallTarget = "{0}[app]" -f $ProjectRoot
& $VenvPython -m pip install -e $InstallTarget
if ($LASTEXITCODE -ne 0) {
    Fail ("Failed to install ForamCalcipy and its 'app' (Streamlit) extra. " +
          "See the pip output above for details.")
}
Write-Ok "ForamCalcipy and the optional Streamlit frontend were installed"

# ----------------------------------------------------------------------------
# 6. Validate the scientific package
# ----------------------------------------------------------------------------

Write-Section "Validating the ForamCalcipy package"

$PackageCheckOutput = & $VenvPython -c "import foramcalcipy; print(getattr(foramcalcipy, '__version__', 'unknown'))" 2>&1
$PackageOk = ($LASTEXITCODE -eq 0)
if ($PackageOk) {
    $pkgVersionText = ($PackageCheckOutput | Select-Object -Last 1).ToString().Trim()
    Write-Ok "foramcalcipy imports successfully (reported version: $pkgVersionText)"
} else {
    Write-ErrMsg "foramcalcipy could not be imported."
    Write-Host ($PackageCheckOutput | Out-String)
}

# ----------------------------------------------------------------------------
# 7. Validate Streamlit
# ----------------------------------------------------------------------------

Write-Section "Validating Streamlit"

$StreamlitCheckOutput = & $VenvPython -m streamlit --version 2>&1
$StreamlitOk = ($LASTEXITCODE -eq 0)
if ($StreamlitOk) {
    $streamlitVersionText = ($StreamlitCheckOutput | Select-Object -Last 1).ToString().Trim()
    Write-Ok "Streamlit available: $streamlitVersionText"
} else {
    Write-ErrMsg "Streamlit could not be run."
    Write-Host ($StreamlitCheckOutput | Out-String)
}

# ----------------------------------------------------------------------------
# 8. Verify the frontend entry point exists
# ----------------------------------------------------------------------------

$AppPath = Join-Path $ProjectRoot "app\foramcalcipy_app.py"
$AppOk = Test-Path -LiteralPath $AppPath
if ($AppOk) {
    Write-Ok "Frontend entry point found: app\foramcalcipy_app.py"
} else {
    Write-WarnMsg ("Frontend entry point not found at 'app\foramcalcipy_app.py'. " +
                    "The Desktop shortcut will still be created, but launching it " +
                    "will fail until this file is present.")
}

# ----------------------------------------------------------------------------
# 9. Environmental data for the default (native) environment
# ----------------------------------------------------------------------------

Write-Section "Installing the environmental data (native environment, about 545 MB)"

# Delegates to `python -m foramcalcipy install`: size + SHA-256 verification against the
# packaged manifest, .part files, no overwrite of an existing file that fails verification.
$EnvDataOk = $false
try {
    & $VenvPython -m foramcalcipy install
    $EnvDataOk = ($LASTEXITCODE -eq 0)
} catch {
    Write-ErrMsg "Environmental data installation failed: $($_.Exception.Message)"
}
if ($EnvDataOk) {
    Write-Ok "Environmental data installed and verified."
} else {
    Write-WarnMsg ("The environmental data are not (all) installed. The default native environment will " +
                   "raise an error naming the missing file until you run: python -m foramcalcipy install " +
                   "(see docs/environment_data.md; offline: --from-dir).")
}

# ----------------------------------------------------------------------------
# 10. Create the Desktop shortcut
# ----------------------------------------------------------------------------

Write-Section "Creating the Desktop shortcut"

$LauncherPath = Join-Path $ProjectRoot "launch_foramcalcipy.bat"
$ShortcutOk = $false

try {
    $DesktopPath = [Environment]::GetFolderPath("Desktop")
    $ShortcutPath = Join-Path $DesktopPath "ForamCalcipy.lnk"

    $WshShell = New-Object -ComObject WScript.Shell
    $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
    $Shortcut.TargetPath = $LauncherPath
    $Shortcut.WorkingDirectory = $ProjectRoot
    $Shortcut.Description = "Launch ForamCalcipy"
    if (Test-Path -LiteralPath $VenvPython) {
        $Shortcut.IconLocation = $VenvPython
    }
    $Shortcut.Save()

    $ShortcutOk = Test-Path -LiteralPath $ShortcutPath
    if ($ShortcutOk) {
        Write-Ok "Desktop shortcut created: $ShortcutPath"
    } else {
        Write-ErrMsg "Shortcut creation reported no error, but the .lnk file was not found afterwards."
    }
} catch {
    Write-ErrMsg "Failed to create the Desktop shortcut: $($_.Exception.Message)"
    Write-Host "  The Python environment itself may still be installed correctly; you can" -ForegroundColor Yellow
    Write-Host "  launch ForamCalcipy manually by double-clicking:" -ForegroundColor Yellow
    Write-Host "  $LauncherPath" -ForegroundColor Yellow
}

# ----------------------------------------------------------------------------
# 11. Summary
# ----------------------------------------------------------------------------

Write-Section "Installation summary"

Write-Host "  Python used         : $PythonVersion ($PythonCommandText)"
Write-Host "  Project path        : $ProjectRoot"
Write-Host "  Virtual environment : $VenvPath"
Write-Host "  foramcalcipy import : $(if ($PackageOk) { 'OK' } else { 'FAILED' })"
Write-Host "  Streamlit           : $(if ($StreamlitOk) { 'OK' } else { 'FAILED' })"
Write-Host "  Environmental data  : $(if ($EnvDataOk) { 'installed and verified' } else { 'NOT installed (see above)' })"
Write-Host "  Desktop shortcut    : $(if ($ShortcutOk) { 'OK' } else { 'FAILED' })"
Write-Host ""

$OverallOk = $PackageOk -and $StreamlitOk -and $EnvDataOk

if (-not $OverallOk) {
    if ($PackageOk -and $StreamlitOk -and -not $EnvDataOk) {
        Write-WarnMsg ("ForamCalcipy and Streamlit are installed, but the environmental data are not " +
                        "(all) installed, so the application is not yet scientifically functional. " +
                        "Run: python -m foramcalcipy install (offline: --from-dir). See INSTALL.md.")
    } else {
        Write-WarnMsg "Installation completed with problems. Review the messages above."
    }
}

# ----------------------------------------------------------------------------
# 12. Optionally launch ForamCalcipy now
# ----------------------------------------------------------------------------

if ($OverallOk -and $AppOk -and [Environment]::UserInteractive) {
    $answer = ""
    try {
        $answer = Read-Host "Launch ForamCalcipy now? [y/N]"
    } catch {
        $answer = ""
    }
    if ($answer -match '^(?i:y|yes)$') {
        Write-Host ""
        Write-Host "Starting ForamCalcipy..."
        Start-Process -FilePath $LauncherPath -WorkingDirectory $ProjectRoot
    }
}

if (-not $OverallOk) {
    exit 1
}

exit 0
