# Setup script to push energy-coach to GitHub
# Repository URL: https://github.com/jonathansunil12345-lang/energy-coach

$repoUrl = "https://github.com/jonathansunil12345-lang/energy-coach.git"

# Try to find git
$gitExe = $null
$possiblePaths = @(
    "git",  # In PATH
    "C:\Program Files\Git\bin\git.exe",
    "C:\Program Files (x86)\Git\cmd\git.exe",
    "$env:LOCALAPPDATA\GitHubDesktop\resources\app\git\cmd\git.exe",
    "$env:ProgramFiles\Git\cmd\git.exe"
)

foreach ($path in $possiblePaths) {
    try {
        if ($path -eq "git") {
            $result = Get-Command git -ErrorAction SilentlyContinue
            if ($result) {
                $gitExe = "git"
                break
            }
        } else {
            if (Test-Path $path) {
                $gitExe = $path
                break
            }
        }
    } catch {
        continue
    }
}

if (-not $gitExe) {
    Write-Host "Git not found. Please install Git for Windows from: https://git-scm.com/download/win"
    Write-Host "Or install GitHub Desktop from: https://desktop.github.com/"
    Write-Host "`nAfter installing Git, run these commands:"
    Write-Host "  git init"
    Write-Host "  git add ."
    Write-Host "  git commit -m 'Initial commit: Energy Coach project'"
    Write-Host "  git remote add origin $repoUrl"
    Write-Host "  git branch -M main"
    Write-Host "  git push -u origin main"
    exit 1
}

Write-Host "Found Git at: $gitExe"
Write-Host "Setting up repository...`n"

# Initialize git if needed
if (-not (Test-Path .git)) {
    Write-Host "Initializing git repository..."
    & $gitExe init
}

# Check current remote
$currentRemote = & $gitExe remote get-url origin 2>$null
if ($LASTEXITCODE -ne 0 -or -not $currentRemote) {
    Write-Host "Adding remote origin..."
    & $gitExe remote add origin $repoUrl
} elseif ($currentRemote -ne $repoUrl) {
    Write-Host "Updating remote origin..."
    & $gitExe remote set-url origin $repoUrl
} else {
    Write-Host "Remote origin already configured correctly."
}

# Add all files
Write-Host "`nStaging files..."
& $gitExe add .

# Check if there are changes to commit
$status = & $gitExe status --porcelain
if ($status) {
    Write-Host "`nCommitting changes..."
    & $gitExe commit -m "Update Energy Coach project"
} else {
    Write-Host "`nNo changes to commit."
}

# Set branch to main if needed
$currentBranch = & $gitExe branch --show-current 2>$null
if (-not $currentBranch) {
    & $gitExe checkout -b main
} elseif ($currentBranch -ne "main") {
    & $gitExe branch -M main
}

Write-Host "`nReady to push! Run the following command:"
Write-Host "  git push -u origin main"
Write-Host "`nOr if you want to force push (overwrite remote):"
Write-Host "  git push -u origin main --force"


