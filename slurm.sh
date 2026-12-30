#!/bin/bash
# 範例：用 Slurm 一次開很多個工作，每個用一張卡，一起算同一個 out/。請照你們的規定改下面幾行。
# 在 tsfinder 資料夾裡送出，數字是要用幾張卡：
#
#   sbatch --array=1-16 ../tsfinder-gpu-tasks-batch3/slurm.sh model
#   sbatch --array=1-16 ../tsfinder-gpu-tasks-batch3/slurm.sh dft
#
# 後面可以加 --only rxn7 或 --split。時間到了被停掉也沒關係，再送出一次會接著算。
#SBATCH --job-name=batch3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=batch3-%A_%a.txt

KIT=${KIT:-../tsfinder-gpu-tasks-batch3}
export TMPDIR=${SLURM_TMPDIR:-/tmp}
case "$1" in
  model) exec uv run --no-sync --with fairchem-core==2.21.0 --with rdkit python "$KIT/batch3.py" "$@" ;;
  dft)   exec uv run --extra gpu --extra embed python "$KIT/batch3.py" "$@" ;;
  *)     echo "用法：sbatch --array=1-16 slurm.sh model，或 dft"; exit 1 ;;
esac
