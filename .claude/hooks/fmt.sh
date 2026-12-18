#!/bin/bash

# No-op while the repo is docs-only.
if [ ! -f Cargo.toml ]; then
    exit 0
fi

# Run cargo fmt across the workspace and capture both stdout and stderr.
output=$(cargo fmt --all 2>&1)
exit_code=$?

if [ $exit_code -eq 0 ]; then
    exit 0
fi

echo "$output" >&2
exit 2
