import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, stdev

ROOT = Path(__file__).resolve().parent
CUDA_RES = ROOT / "resultados"
TARGET_RES = ROOT.parent / "etapa-openmp-target" / "resultados"


def ler_csv(caminho):
    if not caminho.exists():
        return []
    with caminho.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(l for l in f if l.strip() and not l.startswith("#")))


def agrupar(linhas, campo):
    grupos = defaultdict(list)
    for r in linhas:
        n = int(r["N"])
        grupos[n].append(float(r[campo]))
    return grupos


def medianas(linhas, campo):
    return {n: median(vals) for n, vals in sorted(agrupar(linhas, campo).items())}


def desvios(linhas, campo):
    return {
        n: (stdev(vals) if len(vals) > 1 else 0.0)
        for n, vals in sorted(agrupar(linhas, campo).items())
    }


def carregar_dados():
    cuda_det, cuda_com = [], []
    for p in sorted(CUDA_RES.glob("job_*/detalhes.csv")):
        cuda_det.extend(ler_csv(p))
    for p in sorted(CUDA_RES.glob("job_*/resultados.csv")):
        cuda_com.extend(ler_csv(p))

    target_det, target_com = [], []
    for p in sorted(TARGET_RES.glob("job_*/detalhes.csv")):
        target_det.extend(ler_csv(p))
    for p in sorted(TARGET_RES.glob("job_*/resultados.csv")):
        target_com.extend(ler_csv(p))

    return cuda_det, cuda_com, target_det, target_com


def gerar_tabelas():
    cuda_det, cuda_com, target_det, target_com = carregar_dados()

    c_rows = [r for r in cuda_det if r.get("versao") == "cuda"]
    t_rows = [r for r in target_det if r.get("versao") == "target" and r.get("offload_real") == "1"]
    seq_c = medianas([r for r in cuda_com if r.get("versao") == "seq"], "tempo_s")
    seq_t = medianas([r for r in target_com if r.get("versao") == "seq"], "tempo_s")

    c_tot = medianas(c_rows, "tempo_total_s")
    c_dp = desvios(c_rows, "tempo_total_s")
    c_ker = medianas(c_rows, "tempo_kernel_s")
    c_in = medianas(c_rows, "tempo_entrada_s")
    c_out = medianas(c_rows, "tempo_saida_s")

    t_tot = medianas(t_rows, "tempo_total_s")
    t_ker = medianas(t_rows, "tempo_kernel_s")
    t_in = medianas(t_rows, "tempo_entrada_s")
    t_out = medianas(t_rows, "tempo_saida_s")

    tamanhos = sorted(c_tot.keys())
    linhas = []
    linhas.append("# Resultados - CUDA (Tesla V100)\n")
    linhas.append("Experimentos feitos no NPAD (`gpu-8-v100`, Tesla V100-SXM2-16GB), 100 iteracoes, 5 repeticoes (mediana), bloco 16x16.\n")

    linhas.append("## CUDA e referencia sequencial (mesmo job)\n")
    linhas.append("| N | Seq mediana (s) | CUDA total (s) | dp (s) | Kernel (s) | Entrada H2D (s) | Saida D2H (s) | Transferencia (%) | Speedup |")
    linhas.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in tamanhos:
        sp = seq_c[n] / c_tot[n]
        transf_pct = (c_in[n] + c_out[n]) / c_tot[n] * 100.0
        linhas.append(
            f"| {n} | {seq_c[n]:.6f} | {c_tot[n]:.6f} | {c_dp[n]:.6f} | "
            f"{c_ker[n]:.6f} | {c_in[n]:.6f} | {c_out[n]:.6f} | {transf_pct:.1f}% | {sp:.2f}x |"
        )

    linhas.append("\n## Comparacao OpenMP Target vs. CUDA (Tesla V100)\n")
    linhas.append("| N | Target total (s) | CUDA total (s) | Ganho total | Target kernel (s) | CUDA kernel (s) | Ganho kernel | Speedup Target | Speedup CUDA |")
    linhas.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in tamanhos:
        if n not in t_tot:
            continue
        ganho_tot = (t_tot[n] / c_tot[n] - 1.0) * 100.0
        ganho_ker = (t_ker[n] / c_ker[n] - 1.0) * 100.0
        sp_t = seq_t[n] / t_tot[n]
        sp_c = seq_c[n] / c_tot[n]
        linhas.append(
            f"| {n} | {t_tot[n]:.6f} | {c_tot[n]:.6f} | {ganho_tot:+.1f}% | "
            f"{t_ker[n]:.6f} | {c_ker[n]:.6f} | {ganho_ker:+.1f}% | {sp_t:.2f}x | {sp_c:.2f}x |"
        )

    linhas.append("\n## Comparacao de transferencias H2D + D2H\n")
    linhas.append("| N | Target H2D+D2H (s) | CUDA H2D+D2H (s) | Target % total | CUDA % total |")
    linhas.append("|---:|---:|---:|---:|---:|")
    for n in tamanhos:
        if n not in t_tot:
            continue
        t_tr = t_in[n] + t_out[n]
        c_tr = c_in[n] + c_out[n]
        linhas.append(
            f"| {n} | {t_tr:.6f} | {c_tr:.6f} | {t_tr / t_tot[n] * 100:.1f}% | {c_tr / c_tot[n] * 100:.1f}% |"
        )

    texto = "\n".join(linhas) + "\n"
    out = CUDA_RES / "tabelas.md"
    out.write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    gerar_tabelas()
