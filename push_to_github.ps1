# Script to push energy-coach project to GitHub
# Run this script after installing Git and creating a GitHub repository

# Initialize git repository (if not already initialized)
if (-not (Test-Path .git)) {
    git init
}

# Add all files (respecting .gitignore)
git add .

# Create initial commit (if no commits exist)
$hasCommits = git rev-parse --verify HEAD 2>$null
if (-not $hasCommits) {
    git commit -m "Initial commit: Energy Coach project"
} else {
    Write-Host "Repository already has commits. Add and commit new changes manually."
    Write-Host "Run: git add . && git commit -m 'Your commit message'"
}

# Instructions for adding remote and pushing
Write-Host "`nNext steps:"
Write-Host "1. Create a new repository on GitHub (https://github.com/new)"
Write-Host "2. Copy the repository URL (e.g., https://github.com/username/energy-coach.git)"
Write-Host "3. Run the following commands:"
Write-Host "   git remote add origin <your-repo-url>"
Write-Host "   git branch -M main"
Write-Host "   git push -u origin main"
Write-Host "`nOr if the remote already exists:"
Write-Host "   git push -u origin main"


