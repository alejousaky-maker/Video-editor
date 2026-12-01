#!/usr/bin/env bash
# Renders the synthetic demo project with every editing skill (end-to-end smoke test).
set -u
cd "$(dirname "$0")/.."
for s in 90s-commercial funny-viral premium-showcase drop-announcement bts-thrift-story ai-lookbook; do
  echo "=== $s"
  ./rc demo --dir "projects/demo-$s" --skill "$s" --render 2>&1 | grep -E '"qc"|"errors"|"warnings"|"seconds"|ERROR|Traceback|Error' 
done
