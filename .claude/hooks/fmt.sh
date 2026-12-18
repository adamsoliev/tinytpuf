#!/bin/bash

# Run cargo fmt across the workspace and capture both stdout and stderr.
output=$(cargo fmt --all 2>&1)
exit_code=$?

if [ $exit_code -eq 0 ]; then
    exit 0
fi

echo "$output" >&2
exit 2
