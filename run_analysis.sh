#!/usr/bin/env bash
set -euo pipefail

# === 設定 ===
# プロジェクトのルート（このスクリプトの場所を基準）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"
PY_SCRIPT="$PROJECT_DIR/analyze_music.py"

# 解析オプション（必要に応じて変更可）
SR=22050
HOP=2048
EXTRA_OPTS=(--fast --sr "$SR" --hop "$HOP" --plot)

# === 引数 ===
# 第1引数: 対象mp3のファイル名/パターン（未指定なら既定）
TARGET_PATTERN="${1:-M16_MusicBox_long_BPM60.mp3}"

# === venv の準備 ===
# プロジェクト直下に .venv があればそれを使う。なければシステムの python3 を使う。
if [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PY="$PROJECT_DIR/.venv/bin/python"
else
  PY="$(command -v python3 || true)"
  if [[ -z "$PY" ]]; then
    echo "python3 が見つかりません。Homebrewなどでインストールしてください。" >&2
    exit 1
  fi
fi

# === 入力ファイル探索 ===
# 1) カレントディレクトリ直下を優先、2) 見つからなければ再帰検索
shopt -s nullglob

# 探索ターゲットを拡張子別に組み立て
SEARCH_TERMS=("$TARGET_PATTERN")
if [[ "$TARGET_PATTERN" != *.* ]]; then
  SEARCH_TERMS+=("${TARGET_PATTERN}.mp3" "${TARGET_PATTERN}.wav")
fi

CANDIDATES=()
# 直下優先
for term in "${SEARCH_TERMS[@]}"; do
  if [[ -f "$term" ]]; then
    CANDIDATES+=("$term")
  fi
done

# 直下で見つからないなら再帰的に検索
if [[ ${#CANDIDATES[@]} -eq 0 ]]; then
  find_expr=()
  for term in "${SEARCH_TERMS[@]}"; do
    if [[ ${#find_expr[@]} -gt 0 ]]; then
      find_expr+=(-o)
    fi
    find_expr+=(-iname "$term")
  done
  while IFS= read -r -d '' f; do
    CANDIDATES+=("$f")
  done < <(find . -type f \( "${find_expr[@]}" \) -print0 | sort -z)
fi

if [[ ${#CANDIDATES[@]} -eq 0 ]]; then
  echo "対象ファイルが見つかりませんでした: $TARGET_PATTERN" >&2
  exit 1
fi

# 複数見つかった場合は一覧を出して選ばせる
if [[ ${#CANDIDATES[@]} -gt 1 ]]; then
  echo "複数ファイルが見つかりました。番号で選択してください:"
  select choice in "${CANDIDATES[@]}"; do
    [[ -n "${choice:-}" ]] && INPUT_FILE="$choice" && break
  done
else
  INPUT_FILE="${CANDIDATES[0]}"
fi

# 相対 -> 絶対パス（スペース対応）
INPUT_FILE_ABS="$(cd "$(dirname "$INPUT_FILE")" && pwd)/$(basename "$INPUT_FILE")"

# === 実行 ===
echo "▶ 実行: $PY \"$PY_SCRIPT\" \"$INPUT_FILE_ABS\" ${EXTRA_OPTS[*]}"
"$PY" "$PY_SCRIPT" "$INPUT_FILE_ABS" "${EXTRA_OPTS[@]}"
