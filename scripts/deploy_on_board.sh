#!/usr/bin/env bash
set -euo pipefail

# 在泰山派上运行：从 GitHub 拉取最新代码到指定目录。
# 用法：bash deploy_on_board.sh [目标目录]
# 默认目标目录：$HOME/rk3566_vision

REPO_URL="https://github.com/4-Rich/rk3566-vision.git"
TARGET_DIR="${1:-$HOME/rk3566_vision}"

mkdir -p "$TARGET_DIR"
cd "$TARGET_DIR"

if [ -d .git ]; then
  echo "检测到已有 Git 仓库，执行 git pull ..."
  if ! git pull --ff-only; then
    echo "git pull 失败，尝试跳过 TLS 校验 ..."
    GIT_SSL_NO_VERIFY=1 git pull --ff-only
  fi
else
  if [ -n "$(ls -A .)" ]; then
    echo "目标目录非空且不是 Git 仓库：$TARGET_DIR" >&2
    echo "请换一个空目录，或先清理该目录。" >&2
    exit 1
  fi

  TMP_DIR="$(mktemp -d "${TARGET_DIR}.clone.XXXXXX")"
  echo "从 GitHub 拉取代码到 $TARGET_DIR ..."
  if ! git clone "$REPO_URL" "$TMP_DIR"; then
    echo "标准 clone 失败，尝试跳过 TLS 校验 ..."
    rm -rf "$TMP_DIR"
    TMP_DIR="$(mktemp -d "${TARGET_DIR}.clone.XXXXXX")"
    GIT_SSL_NO_VERIFY=1 git clone "$REPO_URL" "$TMP_DIR"
  fi

  cp -a "$TMP_DIR"/. "$TARGET_DIR"/
  rm -rf "$TMP_DIR"
fi

echo ""
echo "代码已就绪：$TARGET_DIR"
echo "接下来执行："
echo "  cd $TARGET_DIR"
echo "  bash scripts/setup_board.sh"
