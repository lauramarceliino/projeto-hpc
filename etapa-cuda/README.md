# Etapa CUDA

Versão em CUDA da simulação de difusão de calor 2D (stencil de 5 pontos), reaproveitando o `heat_common.h` da etapa sequencial.

## Arquivos
- `heat_cuda.cu` — kernel 2D e controle de cópias/tempos na GPU.
- `Makefile` — compila com `nvcc` (`--fmad=false`, `-arch=sm_70`) e roda os testes.
- `run_cuda.slurm` — script do SLURM para rodar o benchmark no NPAD.
- `analise.py` e `graficos.py` — montam `resultados/tabelas.md` e os PNGs em `resultados/graficos/`.

## Como compilar e testar no NPAD

```bash
module load compilers/nvidia/nvhpc/24.11
make
srun --partition=gpu-8-v100 --gres=gpu:1 --cpus-per-task=4 --mem=8G --time=00:05:00 make test
```

O `make test` checa os casos fixos e compara a grade irregular (`N=47`, 211 iterações) com o sequencial usando `compare_grids`.

## Rodando os testes de desempenho

```bash
sbatch run_cuda.slurm
```

O job roda na `gpu-8-v100` com:
- Tamanhos: `4096`, `5793`, `8192`, `11585` e `16384`.
- Iterações e repetições: `100` passos, 1 aquecimento descartado e 5 repetições por tamanho.
- Conferência de assinatura contra o sequencial em toda rodada, salvando os CSVs em `resultados/job_<ID>/`.

## Tabelas e gráficos

```bash
python3 analise.py
python3 graficos.py
```
