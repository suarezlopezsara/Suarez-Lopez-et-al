#!/bin/bash
# SpinePSD setup for macOS: Python 3.13 (if missing) + environment + packages.
# Double-click this file in Finder (or run ./install_mac.command in Terminal).
# Add --render to also install the optional 3D-render packages.
#
# 1. looks for Python 3.13; if missing, installs it with Homebrew if Homebrew is there,
#    otherwise with the official python.org installer (asks for your Mac password once);
# 2. creates the environment in ./env;
# 3. installs everything in requirements.txt;
# 4. checks that SpinePSD's modules import.
set -u
cd "$(dirname "$0")"
WANT=3.13
FALLBACK=3.13.17                    # python.org version used if Homebrew is not available
RENDER=0
[ "${1:-}" = "--render" ] && RENDER=1

say()  { printf '\033[36m%s\033[0m\n' "$*"; }
fail() { printf '\033[31m%s\033[0m\n' "$*"; echo; read -r -p "Press Return to close." _; exit 1; }

find_python() {
    for p in \
        "/Library/Frameworks/Python.framework/Versions/$WANT/bin/python$WANT" \
        "/opt/homebrew/bin/python$WANT" \
        "/usr/local/bin/python$WANT" \
        "$(command -v python$WANT 2>/dev/null)"; do
        if [ -n "$p" ] && [ -x "$p" ] && "$p" -c "import sys, venv; assert sys.version_info[:2] == (3, 13)" 2>/dev/null; then
            echo "$p"; return 0
        fi
    done
    return 1
}

say "== SpinePSD setup =="
echo "Mac: $(sw_vers -productVersion), $(uname -m)"

# 1. Python
PY="$(find_python)"
if [ -n "$PY" ]; then
    echo "Python $WANT found: $PY"
else
    say "Python $WANT not found; installing it..."
    BREW="$(command -v brew || ls /opt/homebrew/bin/brew /usr/local/bin/brew 2>/dev/null | head -1)"
    if [ -n "$BREW" ]; then
        "$BREW" install "python@$WANT" || fail "Homebrew could not install python@$WANT."
    else
        PKG="$(mktemp -d)/python-$FALLBACK-macos11.pkg"
        URL="https://www.python.org/ftp/python/$FALLBACK/python-$FALLBACK-macos11.pkg"
        echo "Downloading $URL"
        curl -fL --progress-bar -o "$PKG" "$URL" || fail "Download failed (internet connection?)."
        echo "Installing (macOS asks for your password; it is not shown while you type)..."
        sudo installer -pkg "$PKG" -target / || fail "The python.org installer did not finish."
        rm -f "$PKG"
    fi
    PY="$(find_python)" || true
    [ -n "$PY" ] || fail "Python $WANT could not be installed automatically. Install it from https://www.python.org/downloads/macos/ and run this again."
    echo "Installed: $PY"
fi

# 2. Environment
if [ ! -x env/bin/python ]; then
    say "Creating the environment in ./env ..."
    "$PY" -m venv env || fail "Could not create the environment."
else
    echo "Environment ./env already exists; reusing it."
fi

# 3. Packages
env/bin/python -m pip install --upgrade pip || fail "pip could not be updated."
env/bin/python -m pip install -r requirements.txt || fail "Some packages failed to install (see the messages above)."
if [ "$RENDER" = 1 ]; then
    env/bin/python -m pip install -r requirements-render.txt || fail "The 3D-render packages failed to install."
    command -v ffmpeg >/dev/null || ls /opt/homebrew/bin/ffmpeg /usr/local/bin/ffmpeg >/dev/null 2>&1 \
        || echo "3D movies also need ffmpeg (e.g. 'brew install ffmpeg')."
fi

# 4. Check
env/bin/python -c "import sys; sys.path.insert(0,'spinepsd'); import pipeline, segment_spines, measure_psd, summarize, curation, stack_io, gui; print('SpinePSD imports ok, Python', sys.version.split()[0])" \
    || fail "Import check failed."
say "Done. Start the GUI by double-clicking run_gui.command."
echo
read -r -p "Press Return to close." _
