# Projeto HPC — Simulação de Difusão de Calor em uma Placa 2D

## 1. Sobre o projeto

Este projeto tem como objetivo desenvolver e avaliar diferentes estratégias de paralelização para a simulação da difusão de calor em uma placa bidimensional, utilizando o método de diferenças finitas (*Finite Difference Method*) com stencil de 5 pontos.

A simulação representa a evolução temporal da temperatura em uma matriz 2D, na qual a temperatura de cada célula é atualizada a partir da média dos seus quatro vizinhos (acima, abaixo, esquerda e direita).

O projeto busca comparar o desempenho de diferentes abordagens computacionais, desde a implementação sequencial até técnicas de paralelização em CPU e GPU.

## 2. Objetivos

- Implementar uma versão sequencial para servir como baseline de desempenho.
- Desenvolver uma implementação híbrida utilizando MPI + OpenMP.
- Desenvolver uma implementação utilizando OpenMP Target para execução em GPU.
- Desenvolver uma implementação utilizando CUDA.
- Avaliar o desempenho das diferentes abordagens.
- Analisar speedup, eficiência e escalabilidade das implementações.

## 3. Fundamentação do problema

A placa é representada por uma matriz bidimensional de valores do tipo `double`, na qual cada elemento representa a temperatura de um ponto.

A atualização ocorre iterativamente, considerando a média dos quatro vizinhos de cada célula:

```text
           cima
             |
esquerda -- célula -- direita
             |
           baixo
```

São utilizadas condições de contorno fixas, como uma das bordas mantida a 100 °C e as demais a 0 °C.

O problema apresenta características adequadas ao modelo BSP (*Bulk Synchronous Parallel*), permitindo a divisão do domínio computacional em regiões independentes, com sincronização entre as etapas de processamento.

## 4. Tecnologias utilizadas

- **Linguagem:** C/C++
- **Compilação:** GCC e Make
- **Paralelismo distribuído:** MPI
- **Paralelismo em CPU:** OpenMP
- **Computação em GPU:** OpenMP Target e CUDA
- **Ambiente de execução:** NPAD/UFRN
- **Controle de versão:** Git e GitHub

## 5. Organização do projeto

```text
projeto-hpc/
│
├── etapa-sequencial/
│   ├── Makefile
│   ├── heat_seq.c
│   ├── heat_common.h
│   ├── compare_grids.c
│   ├── run_seq.slurm
│   └── resultados/
│       ├── resultados.csv
│       └── assinaturas e logs
│
├── etapa-hibrida/
│   ├── Makefile
│   ├── heat_hib.c
│   ├── run_hib.slurm
│   ├── analise.py
│   ├── graficos.py
│   ├── graficos/
│   └── resultados/
│       ├── resultados.csv
│       ├── detalhes.csv
│       └── tabelas.md
│
├── etapa-openmp-target/       # C/OpenMP Target em GPU
│   ├── heat_target.c
│   ├── Makefile
│   ├── run_target.slurm
│   ├── analise.py
│   ├── graficos.py
│   └── resultados/
│       ├── job_2292359/       # NPAD: V100, 5 tamanhos × 5 repetições
│       ├── tabelas.md
│       └── graficos/
│
├── etapa-cuda/                # CUDA em GPU
│   ├── heat_cuda.cu
│   ├── Makefile
│   ├── run_cuda.slurm
│   ├── analise.py
│   ├── graficos.py
│   ├── README.md
│   └── resultados/
│       ├── job_2313284/       # NPAD: V100, 5 tamanhos × 5 repetições
│       ├── tabelas.md
│       └── graficos/
│
├── README.md
└── .gitignore
```

## 6. Implementações

### 6.1. Versão sequencial — Baseline

Implementação inicial utilizada como referência para as comparações de desempenho.

**Status:** Concluída.

Características:
- Processamento sequencial da matriz.
- Atualização iterativa utilizando stencil de 5 pontos.
- Condições de contorno fixas.
- Validação dos resultados.
- Coleta de tempos de execução.

### 6.2. Versão híbrida — MPI + OpenMP

Combina paralelismo distribuído entre processos MPI e paralelismo por threads OpenMP.

**Status:** Concluída (experimentos executados no NPAD).

Características:
- Decomposição 1D por blocos de linhas; cada processo gera apenas as suas linhas.
- Troca de halo (1 linha acima e 1 abaixo) com `MPI_Isend`/`MPI_Irecv`, sobreposta ao cálculo das linhas internas (`-b` usa troca bloqueante).
- OpenMP dentro de cada processo (`MPI_THREAD_FUNNELED`), com inicialização paralela (*first touch*).
- Grade final e assinatura idênticas bit a bit às do sequencial, para qualquer combinação de processos e threads.
- Reutiliza `etapa-sequencial/heat_common.h`.

### 6.3. Versão GPU — OpenMP Target

Implementação em C11 do stencil Jacobi com OpenMP Target, compilada com NVHPC e executada em uma GPU Tesla V100 no NPAD.

**Status:** Implementada, validada no dispositivo e medida no NPAD (job `2292359`).

Características:
- Mantém os dois buffers residentes na GPU e alterna origem/destino por paridade das iterações.
- Confirma offload real em cada kernel e compara a grade irregular com o sequencial bit a bit.
- Mede tempo total, kernels, entrada e saída, com cinco repetições por tamanho.
- Registra os CSVs brutos, logs de compilação/validação e snapshot das fontes em `etapa-openmp-target/resultados/job_2292359/`.

### 6.4. Versão GPU — CUDA

**Status:** Concluída (job `2313284` no NPAD).

Versão paralela escrita diretamente em CUDA para rodar na Tesla V100:
- Cada thread calcula um ponto interno da placa, usando blocos 2D de `16×16`.
- As duas matrizes ficam alocadas na memória da GPU do início ao fim, alternando leitura e escrita a cada passo.
- Compilada com `nvcc` 12.6 (`--fmad=false`) para manter o mesmo resultado do sequencial.
- Separa os tempos de cópia de entrada (H2D), kernel (`cudaEvent_t`) e cópia de saída (D2H).

## 7. Ambiente de execução

Os experimentos serão realizados no ambiente de computação de alto desempenho NPAD/UFRN.

A submissão dos experimentos será realizada por meio do escalonador SLURM.

Acesso ao ambiente:

```bash
ssh -p 4422 usuario@sc2.npad.ufrn.br
```

## 8. Compilação e execução

### Versão sequencial

Acessar o diretório:

```bash
cd ~/projeto-hpc/etapa-sequencial
```

Compilar:

```bash
make
```

Executar os testes de validação:

```bash
make test
```

Submeter o experimento ao SLURM:

```bash
sbatch run_seq.slurm
```

Acompanhar a execução:

```bash
squeue -u $USER
```

Consultar o log:

```bash
tail -f <ID>.out
```

### Versão híbrida (MPI + OpenMP)

```bash
cd ~/projeto-hpc/etapa-hibrida
module load libraries/openmpi/4.1.8-gnu8
make
make test                                  # compara com o sequencial, bit a bit
sbatch run_hib.slurm                       # escala forte, afinidade compacta
AFFINITY=spread sbatch run_hib.slurm      # processos/threads espalhados pelos domínios NUMA
PAIRS="4096:1x1 5793:2x1 8192:4x1" CSV=resultados/fraca.csv sbatch run_hib.slurm   # escala fraca
python3 analise.py > resultados/tabelas.md
python3 graficos.py                        # requer matplotlib
```

No NPAD, o `srun` precisa de `--mpi=pmix` (já incluído no script).

### Versão GPU — CUDA

```bash
cd ~/projeto-hpc/etapa-cuda
module load compilers/nvidia/nvhpc/24.11
make
srun --partition=gpu-8-v100 --gres=gpu:1 --cpus-per-task=4 --mem=8G --time=00:05:00 make test
sbatch run_cuda.slurm
python3 analise.py
python3 graficos.py                        # requer matplotlib
```

## 9. Experimentos e avaliação de desempenho

Os experimentos buscam avaliar o comportamento das implementações considerando diferentes dimensões de matrizes e configurações de processamento.

As métricas analisadas serão:

- **Tempo de execução:** tempo necessário para concluir a simulação.
- **Speedup:** relação entre o tempo sequencial e o tempo paralelo.
- **Eficiência:** aproveitamento dos recursos computacionais utilizados.
- **Escalabilidade:** comportamento do desempenho conforme o aumento dos recursos ou do volume de dados.

Também serão realizadas múltiplas repetições para cada configuração, permitindo analisar a variação dos tempos de execução.

## 10. Resultados — Baseline sequencial

A primeira etapa experimental foi executada no NPAD/UFRN.

Foram utilizadas cinco dimensões de matriz, com cinco repetições para cada dimensão.

| Dimensão (N) | Mínimo (s) | Média (s) | Máximo (s) |
|---:|---:|---:|---:|
| 4096 | 1,212112 | 1,221104 | 1,226527 |
| 5793 | 2,315369 | 2,320445 | 2,325145 |
| 8192 | 4,697499 | 4,719858 | 4,742258 |
| 11585 | 9,599890 | 9,630896 | 9,658060 |
| 16384 | 20,543153 | 20,637785 | 20,716199 |

Total de medições: 25.

Os dados completos estão disponíveis em:

```text
etapa-sequencial/resultados/resultados.csv
```

O baseline sequencial será utilizado como referência para as análises comparativas das implementações paralelas.

## 11. Resultados — Versão híbrida (MPI + OpenMP)

Executada no NPAD, partição `amd-512` (2× AMD EPYC 7713, 128 núcleos, 8 domínios NUMA de 16 núcleos), OpenMPI 4.1.8 com gcc 8.5 (mesmo compilador do baseline), 100 iterações, 5 repetições por configuração (mediana). Todas as execuções reproduziram a assinatura do sequencial.

### Escala forte

| N | Sequencial (s) | 1×8 (s) | Speedup | 1×128 (s) | Speedup | 8×16 (s) | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1,224 | 0,111 | 11,0× | 0,033 | 37,0× | 0,041 | 30,2× |
| 5793 | 2,320 | 0,331 | 7,0× | 0,053 | 43,9× | 0,069 | 33,5× |
| 8192 | 4,721 | 0,595 | 7,9× | 0,307 | 15,4× | 0,313 | 15,1× |
| 11585 | 9,632 | 1,203 | 8,0× | 0,880 | 10,9× | 0,883 | 10,9× |
| 16384 | 20,650 | 2,581 | 8,0× | 2,033 | 10,2× | 2,051 | 10,1× |

(P×T = processos MPI × threads OpenMP, afinidade espalhada.)

![Escala forte](etapa-hibrida/graficos/1_speedup_forte.png)

- O stencil é **limitado por banda de memória**: cada ponto faz 4 somas e 1 multiplicação, mas lê e escreve 5 `double`.
- O speedup é quase linear até 8 núcleos (um por domínio NUMA) e satura em **~10×** para N ≥ 11585: é o limite de banda de memória do nó.
- N = 4096 e 5793 passam desse limite (até 44×) porque as duas grades cabem nos 512 MB de L3 somados do nó.

### Afinidade

![Afinidade](etapa-hibrida/graficos/2_afinidade.png)

- Com afinidade compacta, de 1 a 16 núcleos ficam no **mesmo domínio NUMA**, e um núcleo sozinho já quase satura a banda dele: o ganho é de só ~1,2×.
- Espalhando processos e threads pelos domínios, 8 núcleos rendem 8×. Neste problema, **onde** os núcleos estão importa mais do que **quantos** são.

### Escala fraca

![Escala fraca](etapa-hibrida/graficos/3_escala_fraca.png)

- N cresce com √núcleos, mantendo o trabalho por núcleo constante (até N = 46341 em 128 núcleos).
- A eficiência fica em 90–100% até 8 núcleos e cai pela metade a cada dobra a partir daí: é o mesmo limite de banda.

### Comunicação MPI e balanceamento de carga

![Comunicação](etapa-hibrida/graficos/4_comunicacao.png)

- Em 128 núcleos, todas as divisões P×T dão o mesmo tempo (~2,05 s para N = 16384), mas a fração gasta em comunicação cresce com o número de processos: **1,8% em 8×16 contra 19,1% em 128×1**.
- A divisão em blocos dá no máximo 1 linha de diferença entre processos. O desbalanceamento medido (cálculo máximo ÷ médio) fica em ~1,00 com poucos processos e sobe para 1,2 em 128×1, por disputa de memória, não por divisão desigual.
- A troca de halo sobreposta ao cálculo e a bloqueante ficaram dentro de ±2%: as mensagens são pequenas (1 linha) e, dentro de um nó, não há tempo de comunicação para esconder.

Dados completos: `etapa-hibrida/resultados/` (`resultados.csv`, `detalhes.csv` e `tabelas.md`).

## 12. Resultados — OpenMP Target GPU

Campanha executada na partição `gpu-8-v100`, nó `gpunode1`, GPU Tesla V100-SXM2-16GB, com NVHPC 24.11. Foram usadas 100 iterações por execução e cinco repetições por tamanho. O speedup compara medianas do OpenMP Target e do sequencial medidos no mesmo job e inclui os custos de entrada e saída da GPU.

| N | Sequencial mediano (s) | OpenMP Target total mediano (s) | Speedup | Kernel (s) | Entrada + saída (s) |
|---:|---:|---:|---:|---:|---:|
| 4096 | 2,884384 | 0,088550 | 32,57× | 0,037265 | 0,051331 |
| 5793 | 5,776120 | 0,172696 | 33,45× | 0,071813 | 0,100980 |
| 8192 | 12,272934 | 0,346749 | 35,39× | 0,145609 | 0,201245 |
| 11585 | 28,039185 | 0,686744 | 40,83× | 0,283548 | 0,403347 |
| 16384 | 57,171875 | 1,384493 | 41,29× | 0,580163 | 0,804268 |

O speedup aumenta com o tamanho da grade. O tempo de entrada e saída permanece relevante: em `N=16384`, essas etapas somam cerca de 58% do tempo total, portanto a medição do kernel isolado não representa o tempo percebido pela aplicação. Todos os 25 registros Target confirmam `offload_real=1`, e os testes de dispositivo passaram; a grade `N=47`, com 211 iterações, coincidiu bit a bit com a versão sequencial.

![Tempo total — sequencial e OpenMP Target](etapa-openmp-target/resultados/graficos/1_tempo_total.png)

![Speedup OpenMP Target](etapa-openmp-target/resultados/graficos/2_speedup_target.png)

![Entrada, kernels e saída](etapa-openmp-target/resultados/graficos/3_transferencias.png)

Uma GPU fixa não permite caracterizar escalabilidade fraca clássica nem definir eficiência `S/P` comparável à eficiência por núcleo das versões CPU. Os tamanhos variados mostram o comportamento conforme o volume de entrada. Os gráficos de eficiência forte, escala fraca, comunicação e balanceamento MPI continuam separados como resultados históricos da etapa híbrida, executada em AMD EPYC; não são uma comparação controlada com esta GPU.

Os dados brutos, metadados, fontes e logs estão em `etapa-openmp-target/resultados/job_2292359/`; tabelas reproduzíveis em `etapa-openmp-target/resultados/tabelas.md`.

## 13. Resultados — CUDA e comparação com OpenMP Target

Configuração dos testes (job `2313284`):
- **Hardware:** partição `gpu-8-v100` (nó `gpunode0`), GPU Tesla V100-SXM2-16GB.
- **Compilador e grade:** `nvcc` 12.6 (módulo `nvhpc/24.11`), blocos `16×16`.
- **Execução:** 100 iterações e 5 repetições por tamanho (usando a mediana), alternando com o sequencial e validando a assinatura em todas as rodadas.

### Desempenho do CUDA (mediana de 5 repetições)

| N | Sequencial (s) | CUDA total (s) | Speedup | Kernel (s) | Cópias H2D + D2H (s) | % Cópias |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 3,008676 | 0,083564 | 36,00× | 0,033405 | 0,050072 | 59,9% |
| 5793 | 5,739480 | 0,173338 | 33,11× | 0,073843 | 0,099567 | 57,4% |
| 8192 | 13,412353 | 0,328360 | 40,85× | 0,132676 | 0,195512 | 59,5% |
| 11585 | 27,332759 | 0,649399 | 42,09× | 0,299852 | 0,342235 | 52,7% |
| 16384 | 58,290006 | 1,225632 | 47,56× | 0,534805 | 0,690532 | 56,3% |

### OpenMP Target vs. CUDA na mesma GPU (Tesla V100)

| N | Target total (s) | CUDA total (s) | Diferença total | Target kernel (s) | CUDA kernel (s) | Diferença kernel | Speedup Target | Speedup CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0,088550 | 0,083564 | +6,0% | 0,037265 | 0,033405 | +11,6% | 32,57× | 36,00× |
| 5793 | 0,172696 | 0,173338 | -0,4% | 0,071813 | 0,073843 | -2,7% | 33,45× | 33,11× |
| 8192 | 0,346749 | 0,328360 | +5,6% | 0,145609 | 0,132676 | +9,7% | 35,39× | 40,85× |
| 11585 | 0,686744 | 0,649399 | +5,8% | 0,283548 | 0,299852 | -5,4% | 40,83× | 42,09× |
| 16384 | 1,384493 | 1,225632 | +13,0% | 0,580163 | 0,534805 | +8,5% | 41,29× | 47,56× |

Principais observações:
- **Tempo total:** CUDA ficou na frente em 4 dos 5 tamanhos, abrindo **13%** de vantagem em `N=16384` (**47,56×** contra **41,29×** do OpenMP Target), ajudado principalmente por uma cópia de saída (D2H) mais enxuta.
- **Comportamento do kernel:** Nos tamanhos potência de 2 (`4096`, `8192`, `16384`), o kernel CUDA rendeu **8,5% a 11,6%** a mais por alinhar melhor o acesso à memória com os *warps* de 32 threads. Já nos tamanhos ímpares (`5793` e `11585`), o OpenMP Target ficou um pouco melhor (2,7% a 5,4%), pois o `collapse(2)` lineariza a iteração enquanto o bloco 2D `16×16` perde alinhamento nas linhas ímpares.
- **Peso das cópias CPU ↔ GPU:** Para 100 iterações, transferir os dados entre RAM e VRAM consome **53% a 60%** do tempo total em CUDA (bem próximo dos ~58% do OpenMP Target), sendo o que mais segura o speedup final.

![Tempo total — CPU, OpenMP Target e CUDA](etapa-cuda/resultados/graficos/1_tempo_total_gpu.png)

![Speedup — OpenMP Target vs. CUDA](etapa-cuda/resultados/graficos/2_speedup_target_vs_cuda.png)

![Kernel puro — OpenMP Target vs. CUDA](etapa-cuda/resultados/graficos/3_kernel_target_vs_cuda.png)

![Entrada, kernel e saída em CUDA](etapa-cuda/resultados/graficos/4_transferencias_cuda.png)

Arquivos brutos em `etapa-cuda/resultados/job_2313284/` e tabelas em `etapa-cuda/resultados/tabelas.md`.

## 14. Equipe

**Integrantes:**  
- GILDO CORDEIRO DUARTE 
- DOUGLAS FELIPE DE LIMA SILVA
- LAURA DE FATIMA MARCELINO FONSECA
- SÉRGIO LIMA SILVA DO CARMO 

**Projeto desenvolvido como parte das atividades acadêmicas da disciplina de Computação de Alto Desempenho.**
