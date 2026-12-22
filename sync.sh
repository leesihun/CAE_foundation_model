#!/bin/bash
# Commit all changes, rebase on remote, push. Run from Git Bash: bash sync.sh ["message"]
cd "$(dirname "$0")" || exit 1

BRANCH=main

git add . || exit 1

if ! git diff --cached --quiet; then
    MSG="${1:-$(date '+%Y-%m-%d %H:%M:%S')}"
    git commit -m "$MSG" || exit 1
else
    echo "No changes to commit."
fi

# ls-remote --exit-code returns 2 when the branch does not exist yet (first upload)
git ls-remote --exit-code --heads origin "$BRANCH" > /dev/null
case $? in
    0)
        echo "Pulling remote changes..."
        # --autostash: other programs may write files here while this runs
        if ! git pull --rebase --autostash origin "$BRANCH"; then
            echo "Warning: Failed to pull from remote. You may need to manually sync."
            exit 1
        fi
        # Also catches commits left over from an earlier failed push
        if [ "$(git rev-list --count "origin/$BRANCH..HEAD")" -eq 0 ]; then
            echo "Nothing to push."
            exit 0
        fi
        ;;
    2) echo "Remote is empty: first upload." ;;
    *) echo "Warning: Cannot reach the remote. Changes are committed locally."; exit 1 ;;
esac

echo "Pushing to remote..."
if timeout 1800 git push -u origin "HEAD:$BRANCH" 2>&1; then
    echo "Successfully pushed to remote!"
else
    echo "Warning: Failed to push to remote. Changes are committed locally."
    echo "Run sync.sh again to retry."
    exit 1
fi
