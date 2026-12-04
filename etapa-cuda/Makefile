NVCC = nvcc
GCC = gcc
ARCH ?= sm_70
SEQDIR = ../etapa-sequencial
BUILD = build

CUDAFLAGS = -O3 --fmad=false -arch=$(ARCH)
CFLAGS = -std=c11 -O2 -Wall -Wextra

.PHONY: all clean test

all: $(BUILD)/heat_cuda $(BUILD)/heat_seq $(BUILD)/compare_grids

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/heat_cuda: heat_cuda.cu $(SEQDIR)/heat_common.h | $(BUILD)
	$(NVCC) $(CUDAFLAGS) -I$(SEQDIR) -o $@ $< -lm

$(BUILD)/heat_seq: $(SEQDIR)/heat_seq.c $(SEQDIR)/heat_common.h | $(BUILD)
	$(GCC) $(CFLAGS) -I$(SEQDIR) -o $@ $< -lm

$(BUILD)/compare_grids: $(SEQDIR)/compare_grids.c | $(BUILD)
	$(GCC) -O2 -o $@ $< -lm

test: all
	@echo "Testando casos basicos..."
	@./$(BUILD)/heat_cuda -n 64 -i 20 -c 1 | grep 'VALIDACAO: OK'
	@./$(BUILD)/heat_cuda -n 64 -i 20 -c 2 | grep 'VALIDACAO: OK'
	@echo "Comparando com sequencial..."
	@./$(BUILD)/heat_seq -n 47 -i 211 -c 3 -o $(BUILD)/seq.bin > /dev/null
	@./$(BUILD)/heat_cuda -n 47 -i 211 -c 3 -o $(BUILD)/cuda.bin > /dev/null
	@./$(BUILD)/compare_grids $(BUILD)/seq.bin $(BUILD)/cuda.bin 0
	@echo "Tudo certo! Resultados identicos."

clean:
	rm -rf $(BUILD)
