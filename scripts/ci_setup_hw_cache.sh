#!/usr/bin/env bash
# Configure persistent runner-local build caches for self-hosted hardware-verify jobs.
# Compatible with Linux (GNU) and macOS (BSD / bash 3.2).
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <platform> [--clean]" >&2
    exit 2
fi

PLATFORM="$1"
CLEAN_CACHE="false"
if [ "${2:-}" = "--clean" ] || [ "${2:-}" = "true" ]; then
    CLEAN_CACHE="true"
fi

CACHE_ROOT="${LIBRESPARSE_CI_CACHE_ROOT:-${HOME}/.cache/libresparse-ci}"
TARGET_DIR="${CACHE_ROOT}/target-${PLATFORM}"
PY_TARGET_DIR="${CACHE_ROOT}/python-target-${PLATFORM}"
CAPI_BUILD_DIR="${CACHE_ROOT}/capi-build-${PLATFORM}"
VENV_DIR="${CACHE_ROOT}/venv-${PLATFORM}"
NATIVE_CACHE_DIR="${CACHE_ROOT}/native-baselines"
PIP_CACHE_DIR="${CACHE_ROOT}/pip"

# Maximum size per Cargo target directory before automatic reset (30 GiB in KiB).
MAX_TARGET_KB="${LIBRESPARSE_CI_MAX_TARGET_KB:-31457280}"

if [ "$CLEAN_CACHE" = "true" ]; then
    echo "clean_cache=true: wiping persistent CI caches for platform=${PLATFORM} under ${CACHE_ROOT}"
    rm -rf "$TARGET_DIR" "$PY_TARGET_DIR" "$CAPI_BUILD_DIR" "$VENV_DIR" "$NATIVE_CACHE_DIR"
else
    for dir in "$TARGET_DIR" "$PY_TARGET_DIR"; do
        if [ -d "$dir" ]; then
            size_kb=$(du -sk "$dir" 2>/dev/null | awk '{print $1}')
            if [ -n "$size_kb" ] && [ "$size_kb" -gt "$MAX_TARGET_KB" ]; then
                echo "Cache directory $dir exceeded ${MAX_TARGET_KB} KiB (${size_kb} KiB); resetting to keep disk usage bounded."
                rm -rf "$dir"
            fi
        fi
    done

    if [ -d "$NATIVE_CACHE_DIR" ]; then
        find "$NATIVE_CACHE_DIR" -maxdepth 1 -type f -mtime +30 -delete 2>/dev/null || true
    fi

    if [ -f "${CAPI_BUILD_DIR}/CMakeCache.txt" ]; then
        EXPECTED_CAPI_SRC="$(pwd)/capi"
        if ! grep -qx "CMAKE_HOME_DIRECTORY:INTERNAL=${EXPECTED_CAPI_SRC}" "${CAPI_BUILD_DIR}/CMakeCache.txt"; then
            echo "CMake source directory changed; resetting ${CAPI_BUILD_DIR}"
            rm -rf "$CAPI_BUILD_DIR"
        fi
    fi
fi

mkdir -p "$TARGET_DIR" "$PY_TARGET_DIR" "$CAPI_BUILD_DIR" "$NATIVE_CACHE_DIR" "$PIP_CACHE_DIR"

echo "Persistent runner cache (${PLATFORM}):"
du -sh "$TARGET_DIR" "$PY_TARGET_DIR" "$CAPI_BUILD_DIR" "$NATIVE_CACHE_DIR" "$PIP_CACHE_DIR" 2>/dev/null || true
if [ -d "$VENV_DIR" ]; then
    du -sh "$VENV_DIR" 2>/dev/null || true
fi

if [ -n "${GITHUB_ENV:-}" ]; then
    {
        echo "CARGO_TARGET_DIR=${TARGET_DIR}"
        echo "LIBRESPARSE_PYTHON_TARGET_DIR=${PY_TARGET_DIR}"
        echo "LIBRESPARSE_CAPI_BUILD_DIR=${CAPI_BUILD_DIR}"
        echo "LIBRESPARSE_VENV_DIR=${VENV_DIR}"
        echo "LIBRESPARSE_NATIVE_CACHE_DIR=${NATIVE_CACHE_DIR}"
        echo "PIP_CACHE_DIR=${PIP_CACHE_DIR}"
    } >> "$GITHUB_ENV"
fi
