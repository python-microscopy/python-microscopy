#!/usr/bin/env bash
# Build the end-user installers (Linux/macOS .sh and Windows .bat) with a single
# hash-locked dependency set, so every platform installs the same package versions.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_PYTHON=3.13
PACKAGE_NAME=python-microscopy
SH_TEMPLATE="$SCRIPT_DIR/install-python-microscopy.sh.in"
SH_OUTPUT="$SCRIPT_DIR/install-python-microscopy.sh"
BAT_TEMPLATE="$SCRIPT_DIR/install-python-microscopy.bat.in"
BAT_OUTPUT="$SCRIPT_DIR/install-python-microscopy.bat"

if ! command -v uv &>/dev/null; then
    echo "ERROR: uv must be installed and available in PATH to build the installer." >&2
    exit 1
fi

TMP_REQS=$(mktemp)
TMP_OUTPUT=$(mktemp "$SCRIPT_DIR/.install-python-microscopy.XXXXXX")
trap 'rm -f "$TMP_REQS" "$TMP_OUTPUT"' EXIT

echo "==> Compiling universal requirements for Python $TARGET_PYTHON..."
printf '%s\n' "$PACKAGE_NAME" | uv pip compile - \
    --python-version "$TARGET_PYTHON" \
    --universal \
    --generate-hashes \
    --custom-compile-command "printf '%s\\n' '$PACKAGE_NAME' | uv pip compile - --python-version $TARGET_PYTHON --universal --generate-hashes -o requirements.txt" \
    -o "$TMP_REQS"

# embed <template> <output> <eol: lf|crlf>
embed() {
    local template="$1" output="$2" eol="$3" ors=$'\n'
    # cmd.exe mis-parses labels in LF-only batch files.
    [[ "$eol" == crlf ]] && ors=$'\r\n'
    echo "==> Embedding requirements in $(basename "$output")..."
    # Strip any CRs first so the placeholder matches however the template was checked out.
    tr -d '\r' < "$template" | awk -v reqfile="$TMP_REQS" -v ORS="$ors" '
        $0 == "___EMBEDDED_REQUIREMENTS_PLACEHOLDER___" {
            count++
            while ((getline line < reqfile) > 0) { sub(/\r$/, "", line); print line }
            close(reqfile)
            next
        }
        { print }
        END { if (count != 1) exit 1 }
    ' > "$TMP_OUTPUT"
    chmod 755 "$TMP_OUTPUT"
    mv "$TMP_OUTPUT" "$output"
    echo "==> Built: $output"
}

embed "$SH_TEMPLATE" "$SH_OUTPUT" lf
embed "$BAT_TEMPLATE" "$BAT_OUTPUT" crlf
