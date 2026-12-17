#!/usr/bin/env bash
set -eu
name="$1"
[[ "$name" =~ ^[A-Za-z0-9_-]+$ ]]
test ! -e "logs/$name"
test ! -e "logs/$name.out"
nohup python3 -u src/run_matrix.py "$@" > "logs/$name.out" 2>&1 < /dev/null &
p=$!
echo "$p" > "logs/$name.pid"
echo "launched $p"
