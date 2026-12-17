#!/bin/sh
set -eu
container=$(docker ps --format '{{.ID}} {{.Image}}' | awk '$2 ~ /^qq-battlebot:qu605-offline-v[23]$/ {print $1}')
case "$container" in ''|*'
'*) echo '未找到恰好一个运行中的 v2/v3 容器。'; exit 1;; esac
tool() { docker exec "$container" /usr/local/bin/python /app/ocr_debug.py "$@"; }
case "${1:-list}" in
  list) tool list ;;
  status) tool status ;;
  off) tool disable; tool status ;;
  on) tool enable; tool status ;;
  export)
    if [ "$#" -gt 2 ]; then echo '用法：sh debug.sh export [图编号]'; exit 1; fi
    if [ "$#" -eq 2 ]; then files=$(tool pick "$2"); else files=$(tool pick); fi
    umask 077
    out=$(mktemp -d /root/qq-ocr-debug.XXXXXX)
    for f in $files; do
      docker cp "$container:/state/ocr-debug/$f" "$out/$f"
      chmod 600 "$out/$f"
    done
    printf '%s\n' "已导出到：$out"
    ;;
  *) echo '用法：sh debug.sh list|status|on|off|export [图编号]'; exit 1;;
esac
