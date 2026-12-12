LEAN_NUM_THREADS ?= 2
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTEST ?= $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)
RUFF ?= $(shell if [ -x .venv/bin/ruff ]; then echo .venv/bin/ruff; else echo ruff; fi)

.PHONY: build test test-fast lint oracles check clean

build:
	LEAN_NUM_THREADS=$(LEAN_NUM_THREADS) lake build

test:
	$(PYTEST) -v tests

test-fast:
	$(PYTEST) -q --no-lean-certs tests

lint:
	$(RUFF) check python/tilecert tests scripts
	$(PYTHON) scripts/check_lean_hygiene.py
	bash -n scripts/tilecert-nvcc scripts/tilecert-hipcc

oracles:
	$(PYTHON) scripts/oracle_bank_model.py
	$(PYTHON) scripts/oracle_hardware_models.py
	$(PYTHON) scripts/oracle_f2_algebra.py
	$(PYTHON) scripts/oracle_amd_lds.py
	$(PYTHON) scripts/oracle_linear_layout.py
	@if [ -d third_party/cute-ref ]; then \
		$(PYTHON) scripts/oracle_pycute.py; \
	else \
		echo "Skipping oracle_pycute.py (third_party/cute-ref not present)"; \
	fi
	@if [ -d third_party/cutlass/include ]; then \
		$(PYTHON) scripts/oracle_blockscaled.py; \
	else \
		echo "Skipping oracle_blockscaled.py (third_party/cutlass not present)"; \
	fi
	@if $(PYTHON) -c "import triton._C.libtriton" 2>/dev/null || [ -x "$${TILECERT_TRITON_PYTHON:-$$HOME/.local/share/tilecert-toolkits/pygpu-venv/bin/python}" ]; then \
		$(PYTHON) scripts/oracle_triton_cpp.py; \
	else \
		echo "Skipping oracle_triton_cpp.py (Triton toolkit not installed)"; \
	fi

check: build lint test oracles
	$(PYTHON) scripts/check_lean_hygiene.py --axioms

clean:
	lake clean
