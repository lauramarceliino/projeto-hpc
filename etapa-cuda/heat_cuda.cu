#include "../etapa-sequencial/heat_common.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <math.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "Erro CUDA em %s:%d: %s\n",                       \
                    __FILE__, __LINE__, cudaGetErrorString(err));             \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

typedef struct {
    double total_s, entrada_s, kernel_s, verificacao_s, saida_s;
    int iteracoes, verificacoes;
} HeatTiming;

// Kernel Jacobi 2D: atualiza apenas os pontos internos
__global__ void heat_kernel_2d(const double *u_in, double *u_out, int n)
{
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    int i = blockDim.y * blockIdx.y + threadIdx.y;

    if (i >= 1 && i < n - 1 && j >= 1 && j < n - 1) {
        size_t idx = (size_t)i * (size_t)n + (size_t)j;
        u_out[idx] = 0.25 * (u_in[idx - n] + u_in[idx + n] +
                            u_in[idx - 1] + u_in[idx + 1]);
    }
}

static HeatTiming heat_evolui_cuda(double *h_a, double *h_b, int n,
                                  size_t cells, int max_iter, double tol,
                                  int block_dim)
{
    HeatTiming t = {0};
    size_t bytes_grid = cells * sizeof(double);
    double *d_a = NULL;
    double *d_b = NULL;

    CUDA_CHECK(cudaMalloc((void **)&d_a, bytes_grid));
    CUDA_CHECK(cudaMalloc((void **)&d_b, bytes_grid));

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    double wall_start = heat_wtime();

    // Copia condicoes iniciais e bordas para a GPU
    double t0 = heat_wtime();
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes_grid, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes_grid, cudaMemcpyHostToDevice));
    t.entrada_s = heat_wtime() - t0;

    // Grid 2D de threads
    dim3 block(block_dim, block_dim);
    dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);

    CUDA_CHECK(cudaEventRecord(ev_start, 0));

    // Evolucao temporal com ping-pong entre d_a e d_b
    for (int it = 0; it < max_iter; it++) {
        if ((it & 1) == 0) {
            heat_kernel_2d<<<grid, block>>>(d_a, d_b, n);
        } else {
            heat_kernel_2d<<<grid, block>>>(d_b, d_a, n);
        }
        t.iteracoes = it + 1;

        if (tol > 0.0 && t.iteracoes % 100 == 0) {
            CUDA_CHECK(cudaDeviceSynchronize());
            double tv = heat_wtime();
            double *d_atual = (t.iteracoes & 1) ? d_b : d_a;
            double *h_temp = (t.iteracoes & 1) ? h_b : h_a;
            CUDA_CHECK(cudaMemcpy(h_temp, d_atual, bytes_grid, cudaMemcpyDeviceToHost));
            t.verificacoes++;
            double residuo = heat_residuo(h_temp, n);
            t.verificacao_s += heat_wtime() - tv;
            if (residuo < tol) break;
        }
    }

    CUDA_CHECK(cudaEventRecord(ev_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop));
    t.kernel_s = (double)kernel_ms / 1000.0;

    // Copia resultado final de volta para o host
    t0 = heat_wtime();
    double *d_res = (t.iteracoes & 1) ? d_b : d_a;
    double *h_res = (t.iteracoes & 1) ? h_b : h_a;
    CUDA_CHECK(cudaMemcpy(h_res, d_res, bytes_grid, cudaMemcpyDeviceToHost));
    t.saida_s = heat_wtime() - t0;

    t.total_s = heat_wtime() - wall_start;

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));

    return t;
}

static void uso(const char *prog)
{
    fprintf(stderr,
            "Uso: %s [-n N] [-i ITER] [-c CASO] [-t TOL] [-b BLOCK] [-o ARQ] [-a]\n"
            "  -n N       tamanho da grade (N x N)                     [1024]\n"
            "  -i ITER    maximo de iteracoes                          [1000]\n"
            "  -c CASO    0=placa 1=uniforme 2=linear 3=ruido          [0]\n"
            "  -t TOL     criterio de parada (resíduo)                 [0.0]\n"
            "  -b BLOCK   dimensao do bloco de threads                 [16]\n"
            "  -o ARQ     salva grade em binario\n"
            "  -a         compara com solucao analitica\n",
            prog);
}

static int gravar_grade(const char *caminho, const double *u, size_t cells)
{
    FILE *f = fopen(caminho, "wb");
    if (!f) {
        perror(caminho);
        return 0;
    }
    int ok = fwrite(u, sizeof(*u), cells, f) == cells;
    fclose(f);
    return ok;
}

static int validar(const double *u, int n, int caso, int analitica,
                   double tol, double residuo, int iteracoes)
{
    int ok = 1;
    HeatStats s = heat_estatisticas(u, n);

    int valores_finitos = 1;
    for (size_t k = 0; k < (size_t)n * (size_t)n; k++) {
        if (!isfinite(u[k])) valores_finitos = 0;
    }
    printf("todos os valores finitos              : %s\n", valores_finitos ? "OK" : "FALHOU");
    ok &= valores_finitos;

    int principio_maximo = s.minimo >= T_FRIO && s.maximo <= T_QUENTE;
    printf("princípio do máximo (0 <= T <= 100): %s\n", principio_maximo ? "OK" : "FALHOU");
    ok &= principio_maximo;

    if (caso == CASO_UNIFORME || caso == CASO_LINEAR) {
        double erro = 0.0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double d = fabs(u[IDX(i, j, n)] - heat_valor_inicial(caso, i, j, n));
                if (d > erro) erro = d;
            }
        }
        int ponto_fixo = erro < 1e-10;
        printf("ponto fixo: erro máximo = %.3e       : %s\n", erro, ponto_fixo ? "OK" : "FALHOU");
        ok &= ponto_fixo;
    }

    if (analitica) {
        if (caso != CASO_PLACA || n > 1025) {
            printf("-a ignorado (somente caso 0 com N <= 1025)\n");
        } else {
            int convergiu = tol > 0.0 && residuo < tol && iteracoes % 100 == 0;
            double erro_centro = fabs(s.centro - 0.25 * T_QUENTE);
            int centro_ok = erro_centro < 1e-4;
            double soma2 = 0.0;
            for (int i = 1; i < n - 1; i++) {
                for (int j = 1; j < n - 1; j++) {
                    double e = fabs(u[IDX(i, j, n)] - heat_analitica(i, j, n));
                    soma2 += e * e;
                }
            }
            double rms = sqrt(soma2 / ((double)(n - 2) * (double)(n - 2)));
            int analitica_ok = rms < 0.5;
            printf("convergência (resíduo < tol)          : %s\n", convergiu ? "OK" : "FALHOU");
            printf("centro = %.8f (esperado 25) erro %.2e : %s\n", s.centro, erro_centro, centro_ok ? "OK" : "FALHOU");
            printf("erro RMS vs. solução analítica = %.3e : %s\n", rms, analitica_ok ? "OK" : "FALHOU");
            ok &= convergiu && centro_ok && analitica_ok;
        }
    }
    printf("VALIDACAO: %s\n", ok ? "OK" : "FALHOU");
    return ok;
}

int main(int argc, char **argv)
{
    int n = 1024, max_iter = 1000, caso = CASO_PLACA;
    int block_dim = 16;
    int analitica = 0, opt;
    double tol = 0.0;
    const char *arquivo = NULL;

    while ((opt = getopt(argc, argv, "n:i:c:t:b:o:ah")) != -1) {
        switch (opt) {
        case 'n': n = atoi(optarg); break;
        case 'i': max_iter = atoi(optarg); break;
        case 'c': caso = atoi(optarg); break;
        case 't': tol = atof(optarg); break;
        case 'b': block_dim = atoi(optarg); break;
        case 'o': arquivo = optarg; break;
        case 'a': analitica = 1; break;
        case 'h': uso(argv[0]); return 0;
        default: uso(argv[0]); return 1;
        }
    }

    if (n < 3 || max_iter < 0 || block_dim <= 0 || block_dim > 32) {
        uso(argv[0]);
        return 1;
    }

    int dispositivos = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&dispositivos);
    if (dev_err != cudaSuccess || dispositivos < 1) {
        fprintf(stderr, "Erro: nenhuma GPU encontrada.\n");
        return 3;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    printf("dispositivos_target = %d\n", dispositivos);
    printf("gpu_nome            = %s\n", prop.name);
    printf("offload_real        = 1\n");
    printf("block_dim           = %dx%d\n", block_dim, block_dim);

    size_t cells = (size_t)n * (size_t)n;
    size_t bytes_grid = cells * sizeof(double);
    double *a = heat_aloca(n);
    double *b = heat_aloca(n);

    heat_inicializa(a, n, caso);
    memcpy(b, a, bytes_grid);

    HeatTiming timing = heat_evolui_cuda(a, b, n, cells, max_iter, tol, block_dim);

    int iteracoes = timing.iteracoes;
    double *resultado = (iteracoes & 1) ? b : a;
    double residuo = heat_residuo(resultado, n);
    HeatStats s = heat_estatisticas(resultado, n);

    double mpoints = (double)(n - 2) * (double)(n - 2) * (double)iteracoes /
                     (timing.total_s > 0.0 ? timing.total_s : 1e-9) / 1e6;

    unsigned long long bytes_h2d = 2ULL * (unsigned long long)bytes_grid;
    unsigned long long bytes_d2h = (unsigned long long)(timing.verificacoes + 1) *
                                   (unsigned long long)bytes_grid;

    printf("== heat_cuda ==\n");
    printf("N               = %d\n", n);
    printf("caso            = %d\n", caso);
    printf("iteracoes       = %d\n", iteracoes);
    printf("tempo_total_s   = %.9f\n", timing.total_s);
    printf("tempo_kernel_s  = %.9f\n", timing.kernel_s);
    printf("tempo_verif_s   = %.9f\n", timing.verificacao_s);
    printf("tempo_entrada_s = %.9f\n", timing.entrada_s);
    printf("tempo_saida_s   = %.9f\n", timing.saida_s);
    printf("mpontos_por_s   = %.3f\n", mpoints);
    printf("soma            = %.15e\n", s.soma);
    printf("norma_L2        = %.15e\n", s.norma_l2);
    printf("minimo          = %.15e\n", s.minimo);
    printf("maximo          = %.15e\n", s.maximo);
    printf("centro          = %.15e\n", s.centro);
    printf("perto_da_borda  = %.15e\n", s.perto_borda);
    printf("residuo         = %.6e\n", residuo);
    printf("bytes_h2d_estimados = %llu\n", bytes_h2d);
    printf("bytes_d2h_estimados = %llu\n", bytes_d2h);
    printf("CSV,cuda,%d,%d,1,1,%.9f\n", n, iteracoes, timing.total_s);
    printf("DET,cuda,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%llu,%llu,%d,%d\n",
           n, iteracoes, timing.total_s, timing.kernel_s, timing.verificacao_s,
           timing.entrada_s, timing.saida_s,
           bytes_h2d, bytes_d2h, 1, dispositivos);

    int output_ok = !arquivo || gravar_grade(arquivo, resultado, cells);
    int validation_ok = validar(resultado, n, caso, analitica, tol, residuo, iteracoes);

    free(a);
    free(b);
    return output_ok && validation_ok ? 0 : 2;
}
