#!/bin/bash
#SBATCH --job-name=heat_cuda
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --partition=gpu-8-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -euo pipefail
export LC_ALL=C

MODULE=${MODULE:-compilers/nvidia/nvhpc/24.11}
SIZES=${SIZES:-"4096 5793 8192 11585 16384"}
ITER=${ITER:-100}
REPS=${REPS:-5}
BLOCK=${BLOCK:-16}

JOB=${SLURM_JOB_ID:-0}
PART=${SLURM_JOB_PARTITION:-local}
NODE=$(hostname)
ROOT=$(pwd)
RES="$ROOT/resultados/job_${JOB}"
CSV="$RES/resultados.csv"
DET="$RES/detalhes.csv"

mkdir -p "$RES"

module load "$MODULE"

{
    echo "data=$(date '+%F %T %Z')"
    echo "job=$JOB particao=$PART no=$NODE block=${BLOCK}x${BLOCK}"
    nvidia-smi -L 2>&1 || true
    nvcc --version 2>&1 || true
} > "$RES/ambiente.txt"

make clean
make
make test

echo "versao,N,iteracoes,processos,threads,tempo_s,rep,particao,job" > "$CSV"
echo "versao,N,iteracoes,tempo_total_s,tempo_kernel_s,tempo_verificacao_s,tempo_entrada_s,tempo_saida_s,bytes_h2d_estimados,bytes_d2h_estimados,offload_real,dispositivos,rep,particao,no,job,device" > "$DET"

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ',' || echo "desconhecida")

for N in $SIZES; do
    echo "=== Aquecimento N=$N ==="
    ./build/heat_seq -n "$N" -i "$ITER" > /dev/null
    ./build/heat_cuda -n "$N" -i "$ITER" -b "$BLOCK" > /dev/null

    for rep in $(seq 1 "$REPS"); do
        if [ $((rep % 2)) -eq 1 ]; then
            seq_out=$(./build/heat_seq -n "$N" -i "$ITER")
            gpu_out=$(./build/heat_cuda -n "$N" -i "$ITER" -b "$BLOCK")
        else
            gpu_out=$(./build/heat_cuda -n "$N" -i "$ITER" -b "$BLOCK")
            seq_out=$(./build/heat_seq -n "$N" -i "$ITER")
        fi

        seq_sig=$(printf '%s\n' "$seq_out" | grep -E '^(soma|norma_L2|minimo|maximo|centro|perto_da_borda|residuo) ')
        gpu_sig=$(printf '%s\n' "$gpu_out" | grep -E '^(soma|norma_L2|minimo|maximo|centro|perto_da_borda|residuo) ')
        if [ "$seq_sig" != "$gpu_sig" ]; then
            echo "Erro: assinatura diferente em N=$N rep=$rep" >&2
            exit 1
        fi

        seq_line=$(printf '%s\n' "$seq_out" | grep '^CSV,')
        gpu_line=$(printf '%s\n' "$gpu_out" | grep '^CSV,')
        det_line=$(printf '%s\n' "$gpu_out" | grep '^DET,')

        printf '%s,%s,%s,%s\n' "${seq_line#CSV,}" "$rep" "$PART" "$JOB" >> "$CSV"
        printf '%s,%s,%s,%s\n' "${gpu_line#CSV,}" "$rep" "$PART" "$JOB" >> "$CSV"
        printf '%s,%s,%s,%s,%s,%s\n' "${det_line#DET,}" "$rep" "$PART" "$NODE" "$JOB" "$GPU" >> "$DET"

        echo "N=$N rep=$rep | seq=$(printf '%s\n' "$seq_line" | cut -d, -f7)s | cuda=$(printf '%s\n' "$gpu_line" | cut -d, -f7)s"
    done
done

echo "Finalizado! Arquivos salvos em $RES"
