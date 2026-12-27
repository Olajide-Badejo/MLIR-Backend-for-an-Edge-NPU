# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# Packages the LLVM and MLIR build at C:\dev\llvm-project\build into the
# prebuilt toolchain that CI downloads (docs/adr/0016). It is run by hand,
# once per LLVM pin, and its output is uploaded to the GitHub release
# toolchain-llvm-23.1.8-msvc. It reads the LLVM tree and never writes to it.
#
#   powershell -ExecutionPolicy Bypass -File scripts\package-llvm.ps1
#   gh release create toolchain-llvm-23.1.8-msvc --title "LLVM 23.1.8, MSVC" `
#       --notes-file C:\dev\llvm-23.1.8-msvc-x64.zip.manifest.json `
#       C:\dev\llvm-23.1.8-msvc-x64.zip C:\dev\llvm-23.1.8-msvc-x64.zip.sha256
#
# What it does:
#   1. refuses unless the build finished (C:\dev\llvm-build.done);
#   2. installs the build tree into a fresh prefix with cmake --install;
#   3. adds lit, which an install prefix does not carry: llvm-lit lives only in
#      the build tree and hard codes the source tree's path. lit's sources are
#      copied to share\llvm-lit and a relocatable bin\llvm-lit.py is written,
#      which is the exact path LLVMConfig.cmake names as the default external
#      lit for an install with LLVM_INSTALL_UTILS, so a project configured
#      against the prefix finds it with no extra flag;
#   4. checks that everything this project's configure and check-npu need is
#      in the prefix, and fails naming what is missing;
#   5. writes a manifest, zips the prefix and writes its SHA-256.

[CmdletBinding()]
param(
    [string]$BuildDir = "C:\dev\llvm-project\build",
    [string]$SourceDir = "C:\dev\llvm-project",
    [string]$Prefix = "C:\dev\llvm-install",
    [string]$OutDir = "C:\dev",
    [string]$Name = "llvm-23.1.8-msvc-x64",
    [string]$DoneMarker = "C:\dev\llvm-build.done",
    [string]$BuildScript = "C:\dev\llvm-build.cmd",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

function Fail([string]$message) {
    # Not Write-Error: under ErrorActionPreference Stop it throws, and the
    # message arrives wrapped in a PowerShell stack trace.
    [Console]::Error.WriteLine("package-llvm: $message")
    exit 1
}

# GitHub refuses release assets of 2 GiB or more.
$MaxAssetBytes = 2GB - 1

if (-not (Test-Path $DoneMarker)) {
    Fail "$DoneMarker does not exist, so the LLVM build has not finished."
}
if (Test-Path $Prefix) {
    if (-not $Force) {
        Fail "$Prefix already exists. Pass -Force to replace it."
    }
    Remove-Item -Recurse -Force $Prefix
}

$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmake) { $cmake = "C:\Program Files\CMake\bin\cmake.exe" }
if (-not (Test-Path $cmake)) { Fail "cmake not found on PATH or at $cmake." }

Write-Host "package-llvm: installing $BuildDir into $Prefix"
& $cmake --install $BuildDir --prefix $Prefix
if ($LASTEXITCODE -ne 0) { Fail "cmake --install failed with exit code $LASTEXITCODE." }

# lit, from the same source tree the build used, so its version is the pin's.
$litSource = Join-Path $SourceDir "llvm\utils\lit"
$litDest = Join-Path $Prefix "share\llvm-lit"
New-Item -ItemType Directory -Force $litDest | Out-Null
Copy-Item (Join-Path $litSource "lit.py") $litDest
Copy-Item -Recurse (Join-Path $litSource "lit") (Join-Path $litDest "lit")
Get-ChildItem -Recurse -Directory -Filter "__pycache__" $litDest | Remove-Item -Recurse -Force

$wrapper = @'
#!/usr/bin/env python3
# Relocatable llvm-lit for an installed LLVM, written by npu-mlir's
# scripts/package-llvm.ps1. It runs the lit copied into share/llvm-lit.
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, os.pardir, "share", "llvm-lit"))

from lit.main import main

if __name__ == "__main__":
    main()
'@
# LF line endings and no byte order mark, so Python reads the shebang line.
[System.IO.File]::WriteAllText((Join-Path $Prefix "bin\llvm-lit.py"), $wrapper.Replace("`r`n", "`n"))

$required = @(
    "lib\cmake\mlir\MLIRConfig.cmake",
    "lib\cmake\llvm\LLVMConfig.cmake",
    "bin\FileCheck.exe",
    "bin\not.exe",
    "bin\count.exe",
    "bin\mlir-tblgen.exe",
    "bin\llvm-lit.py",
    "share\llvm-lit\lit\main.py",
    "lib\llvm_gtest.lib",
    "lib\llvm_gtest_main.lib",
    "include\llvm-gtest\gtest\gtest.h",
    "python_packages\mlir_core\mlir\ir.py"
)
$missing = @($required | Where-Object { -not (Test-Path (Join-Path $Prefix $_)) })
if ($missing.Count -gt 0) {
    Fail ("the prefix is missing: " + ($missing -join ", "))
}

$llvmSha = (& git -C $SourceDir rev-parse HEAD).Trim()
$llvmTag = (& git -C $SourceDir describe --tags --exact-match 2>$null)
if ($llvmTag) { $llvmTag = $llvmTag.Trim() } else { $llvmTag = "unknown" }
$configure = ""
# ReadAllText rather than Get-Content -Raw: in Windows PowerShell the latter
# returns a string decorated with PSPath, PSDrive and other note properties,
# and ConvertTo-Json serialises all of them, local paths included.
if (Test-Path $BuildScript) { $configure = [System.IO.File]::ReadAllText($BuildScript) }

$manifest = [ordered]@{
    name            = $Name
    llvm_tag        = $llvmTag
    llvm_sha        = $llvmSha
    build_dir       = $BuildDir
    build_script    = $configure
    packaged_utc    = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    lit             = "share/llvm-lit, copied from llvm/utils/lit; bin/llvm-lit.py runs it"
}

# The manifest is published twice, as the release notes and inside the zip,
# and the build script it records names tools under the local Windows profile
# (its PATH line, for one). Every string field has the profile directory
# replaced by the literal %USERPROFILE%, matched case insensitively and with
# either slash style, or a mix of them, between its components.
function ConvertTo-RedactedText([string]$text) {
    if (-not $text -or -not $env:USERPROFILE) { return $text }
    $parts = $env:USERPROFILE -split '[\\/]+' | Where-Object { $_ }
    $pattern = ($parts | ForEach-Object { [regex]::Escape($_) }) -join '[\\/]+'
    # Stop at a component boundary, so a profile directory named ab does not
    # eat the start of a sibling named abc.
    $pattern += '(?=$|[\\/;"''\s])'
    return [regex]::Replace($text, $pattern, '%USERPROFILE%',
        [System.Text.RegularExpressions.RegexOptions]::IgnoreCase)
}
foreach ($key in @($manifest.Keys)) {
    if ($manifest[$key] -is [string]) {
        $manifest[$key] = ConvertTo-RedactedText $manifest[$key]
    }
}
New-Item -ItemType Directory -Force $OutDir | Out-Null
$archive = Join-Path $OutDir "$Name.zip"
$manifestPath = "$archive.manifest.json"
# UTF-8 without a byte order mark, which Out-File -Encoding utf8 would write
# in Windows PowerShell and which JSON readers and release notes then carry.
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($manifestPath, ($manifest | ConvertTo-Json), $utf8NoBom)
Copy-Item $manifestPath (Join-Path $Prefix "npu-mlir-toolchain.json")

if (Test-Path $archive) { Remove-Item -Force $archive }
Write-Host "package-llvm: compressing $Prefix into $archive"
# bsdtar ships with Windows 10 and later, is much faster than
# Compress-Archive, and has no 2 GB per file limit. -a picks zip from the
# extension.
& "$env:SystemRoot\System32\tar.exe" -a -c -f $archive -C $Prefix .
if ($LASTEXITCODE -ne 0) { Fail "tar failed with exit code $LASTEXITCODE." }

$size = (Get-Item $archive).Length
$hash = (Get-FileHash -Algorithm SHA256 $archive).Hash.ToLowerInvariant()
"$hash  $Name.zip" | Out-File -FilePath "$archive.sha256" -Encoding ascii -NoNewline

Write-Host ("package-llvm: {0} is {1:N0} bytes, sha256 {2}" -f $archive, $size, $hash)
if ($size -gt $MaxAssetBytes) {
    Fail ("the archive is {0:N0} bytes, over GitHub's 2 GiB release asset limit. " -f $size +
          "It cannot be uploaded as one asset; see docs/adr/0016.")
}
Write-Host "package-llvm: done. Upload $archive and $archive.sha256 to the release."
