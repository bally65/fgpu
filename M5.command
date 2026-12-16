#!/bin/zsh
set -eu
cd ${0:A:h}/qwen3
print 'Qwen3 8B + 0.6B · M5 原生 Fortran · 單輪對話'
print '1 一般文字　2 規律輸出　3 複製原文　4 Core ML 實驗（短題）'
read 'choice?請選模式，直接按 Enter 使用 1 > '
read -r 'prompt?請輸入問題 > '
[[ -n $prompt ]] || exit 0
case ${choice:-1} in
  1) ./run_m5 dual "$prompt" 256 2 ;;
  2) ./run_m5 dual "$prompt" 256 3 ;;
  3) ./run_m5 lookup "$prompt" 256 ;;
  4) ./run_m5 ane "$prompt" 256 2 ;;
  *) echo '請選 1 至 4'; exit 1 ;;
esac
