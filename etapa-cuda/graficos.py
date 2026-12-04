from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analise import carregar_dados, medianas

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "graficos"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#dce2e8",
    "grid.linewidth": 0.7,
    "legend.frameon": False,
})

AZUL = "#2878b5"
VERDE = "#22966b"
LARANJA = "#e47b32"
CINZA = "#65717d"


def salvar(fig, nome, titulo):
    fig.suptitle(titulo, x=0.06, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / nome, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    cuda_det, cuda_com, target_det, target_com = carregar_dados()

    c_rows = [r for r in cuda_det if r.get("versao") == "cuda"]
    t_rows = [r for r in target_det if r.get("versao") == "target" and r.get("offload_real") == "1"]
    seq_c = medianas([r for r in cuda_com if r.get("versao") == "seq"], "tempo_s")
    seq_t = medianas([r for r in target_com if r.get("versao") == "seq"], "tempo_s")

    c_tot = medianas(c_rows, "tempo_total_s")
    c_ker = medianas(c_rows, "tempo_kernel_s")
    c_in = medianas(c_rows, "tempo_entrada_s")
    c_out = medianas(c_rows, "tempo_saida_s")

    t_tot = medianas(t_rows, "tempo_total_s")
    t_ker = medianas(t_rows, "tempo_kernel_s")

    ns = sorted(c_tot.keys())
    labels = [str(n) for n in ns]
    x = np.arange(len(ns))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(labels, [seq_c[n] for n in ns], marker="o", color=LARANJA, linewidth=2, label="Sequencial (CPU)")
    ax.plot(labels, [t_tot[n] for n in ns], marker="s", color=AZUL, linewidth=2, label="OpenMP Target (V100)")
    ax.plot(labels, [c_tot[n] for n in ns], marker="^", color=VERDE, linewidth=2, label="CUDA (V100)")
    ax.set_xlabel("Tamanho da grade (N)")
    ax.set_ylabel("Tempo total mediano (s) - escala log")
    ax.set_yscale("log")
    ax.legend()
    salvar(fig, "1_tempo_total_gpu.png", "Tempo total: Sequencial vs. OpenMP Target vs. CUDA")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sp_t = [seq_t[n] / t_tot[n] for n in ns]
    sp_c = [seq_c[n] / c_tot[n] for n in ns]
    w = 0.36
    b1 = ax.bar(x - w / 2, sp_t, width=w, color=AZUL, label="OpenMP Target")
    b2 = ax.bar(x + w / 2, sp_c, width=w, color=VERDE, label="CUDA")
    ax.bar_label(b1, fmt="%.1fx", padding=3, fontsize=8)
    ax.bar_label(b2, fmt="%.1fx", padding=3, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Tamanho da grade (N)")
    ax.set_ylabel("Speedup vs. Sequencial (mesmo job)")
    ax.set_ylim(0, max(sp_c) * 1.18)
    ax.legend()
    salvar(fig, "2_speedup_target_vs_cuda.png", "Speedup na Tesla V100: OpenMP Target vs. CUDA")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    k_t = [t_ker[n] * 1000.0 for n in ns]
    k_c = [c_ker[n] * 1000.0 for n in ns]
    b1 = ax.bar(x - w / 2, k_t, width=w, color=AZUL, label="Kernel OpenMP Target")
    b2 = ax.bar(x + w / 2, k_c, width=w, color=VERDE, label="Kernel CUDA")
    ax.bar_label(b1, fmt="%.0f", padding=3, fontsize=8)
    ax.bar_label(b2, fmt="%.0f", padding=3, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Tamanho da grade (N)")
    ax.set_ylabel("Tempo de kernel puro (ms)")
    ax.set_ylim(0, max(max(k_t), max(k_c)) * 1.18)
    ax.legend()
    salvar(fig, "3_kernel_target_vs_cuda.png", "Tempo de kernel puro: OpenMP Target vs. CUDA")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    h2d = np.array([c_in[n] for n in ns])
    ker = np.array([c_ker[n] for n in ns])
    d2h = np.array([c_out[n] for n in ns])
    ax.bar(x, h2d, width=0.55, color=LARANJA, label="Entrada H2D")
    ax.bar(x, ker, width=0.55, bottom=h2d, color=VERDE, label="Kernel GPU")
    ax.bar(x, d2h, width=0.55, bottom=h2d + ker, color=CINZA, label="Saida D2H")
    for i, n in enumerate(ns):
        tot = h2d[i] + ker[i] + d2h[i]
        pct = (h2d[i] + d2h[i]) / tot * 100.0
        ax.text(i, tot * 1.02, f"{pct:.0f}% PCIe", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Tamanho da grade (N)")
    ax.set_ylabel("Tempo mediano (s)")
    ax.set_ylim(0, max(h2d + ker + d2h) * 1.18)
    ax.legend()
    salvar(fig, "4_transferencias_cuda.png", "Composicao do tempo em CUDA: Entrada, Kernel e Saida")

    print(f"Graficos salvos em {OUT}")


if __name__ == "__main__":
    main()
