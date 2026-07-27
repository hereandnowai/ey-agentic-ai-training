#!/usr/bin/env bash
# ==============================================================================
#  PRE-COMMIT SAFETY CHECK — does the staged content contain a real secret?
# ==============================================================================
#
#  WHY THIS EXISTS
#     A key committed to git is there forever, even if you delete it in the next
#     commit. Scanners crawl public repositories looking for exactly this.
#     This script compares the STAGED changes against the real values in .env,
#     so it cannot be fooled by an illustrative placeholder that merely looks
#     like a key.
#
#  IT EXITS NON-ZERO ON A REAL MATCH, so it stops a commit rather than printing
#  a warning nobody reads. That distinction matters: a check that only warns is
#  a check that eventually gets ignored.
#
#  USAGE
#     bash scripts/check_no_secrets.sh && git commit -m "..."
#
#  Or install it as a git hook so it runs automatically:
#     ln -s ../../scripts/check_no_secrets.sh .git/hooks/pre-commit
# ==============================================================================

set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

if [ ! -f .env ]; then
    echo "  no .env file, nothing to compare against"
    exit 0
fi

staged=$(git diff --cached)
if [ -z "$staged" ]; then
    echo "  nothing staged"
    exit 0
fi

found=0

# Compare against the ACTUAL secret values, not against patterns that merely
# look secret-ish. Only values long enough to be real credentials are checked.
while IFS='=' read -r name value; do
    case "$name" in
        ''|'#'*) continue ;;
    esac
    value=$(printf '%s' "$value" | tr -d '"'"'"' \r')
    [ ${#value} -lt 20 ] && continue                    # too short to be a credential
    case "$value" in
        *your-*|*-goes-here|*PUT-A-REAL-KEY*) continue ;;   # placeholders, not real
    esac
    if printf '%s' "$staged" | grep -qF -- "$value"; then
        echo "  LEAK: the real value of $name appears in staged content"
        found=1
    fi
done < .env

if [ "$found" -eq 1 ]; then
    echo
    echo "  COMMIT BLOCKED. Remove the secret, then stage again."
    exit 1
fi

echo "  no real secrets in staged content"
exit 0
