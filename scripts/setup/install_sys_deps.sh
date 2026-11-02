#!/bin/bash
# 以 root 安装 RLinf requirements/sys_deps.sh 列出的系统包。
# sys_deps.sh 通过 sudo 调 apt，而 sudo 会清掉代理变量，导致连不上 apt 源；
# 本机本来就是 root，这里去掉 sudo 前缀后执行同一份脚本，代理得以保留。
set -e
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
source $ROOT/scripts/net_env.sh
[ "$(id -u)" -eq 0 ] || { echo "需要 root 运行" >&2; exit 1; }
tmp=$(mktemp)
sed 's/\bsudo -n true\b/true/; s/\bsudo //g' $ROOT/RLinf/requirements/sys_deps.sh > "$tmp"
bash "$tmp" "$@"
rm -f "$tmp"
