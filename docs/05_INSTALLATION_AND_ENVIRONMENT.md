# 05 — INSTALLATION AND ENVIRONMENT

Verified against the machine this repository lives on, on **2026-11-04**. Commands marked
**[verified]** were executed during documentation; commands marked **[unverified]** are
documented from tool behaviour but were not run here (mainly GPU/NPU variants).

---

## 1. What is already installed

| Component | Value | How verified |
|---|---|---|
| OS | Windows 11 Pro for Workstations, build 26300 | `platform.platform()` |
| CPU | AMD Ryzen AI 7 350 w/ Radeon 860M, 8C/16T | `Win32_Processor.Name` |
| RAM | 15.02 GiB usable (~16 GB installed) | `Win32_ComputerSystem.TotalPhysicalMemory` |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB, driver 592.82, CC (12,0) | `nvidia-smi`, `torch.cuda.get_device_capability` |
| NPU | "NPU Compute Accelerator Device", `PCI\VEN_1022&DEV_17F0&SUBSYS_8DD2103C&REV_20`, status OK | `Win32_PnPEntity` |
| iGPU | AMD Radeon 860M (RDNA 3.5), driver 32.0.22042.8003 | `Win32_PnPSignedDriver` |
| Python | 3.12.13 (CPython, MSC v.1944, 64-bit) | `sys.version` |
| Venv | `.venv/` in the repo root | `ls .venv/Scripts` |
| Package manager | `uv` (see `uv.lock`, `Makefile`) | file evidence |
| torch | 2.14.1+**cu130** | `torch.__version__` |
| CUDA execution | **working** (`torch.zeros(1,device="cuda")+1` → 1.0) | live probe |
| ONNX Runtime | 1.24.4, providers `['DmlExecutionProvider','CPUExecutionProvider']` | `ort.get_available_providers()` |
| numpy / pandas / scipy | 2.5.4 / 3.1.0 / 1.18.1 | live probe |
| sklearn / lightgbm / arch / statsmodels | 1.9.1 / 4.7.0 / 8.0.0 / 0.15.0 | live probe |
| yfinance / pyarrow / psutil | 1.7.0 / — / 7.2.2 | live probe / import |
| streamlit | **not installed** | `ModuleNotFoundError` |

**Doc drift warning:** `docs/sources.md` still lists torch `+cu126`, numpy `2.4.2`,
pandas `3.0.1`, scipy `1.17.1`, statsmodels `0.14.6` and claims CUDA falls back to CPU. Those
values are out of date (audit F11).

---

## 2. Reproduce the environment from scratch

### 2.1 CPU-only (works on any laptop, R8-compliant)

```bash
# [verified] pattern from Makefile:setup
uv venv --python 3.12 .venv
uv pip install -e ".[dev]"
```

This installs `pyproject.toml`'s list only. It will **not** install torch, onnx, onnxruntime,
psutil or streamlit, because they are not declared (audit F10). Add them explicitly for a full
environment:

```bash
# [verified] package names; these resolve to the versions in uv.lock
uv pip install torch onnx onnxruntime psutil threadpoolctl streamlit
```

### 2.2 CUDA (RTX 5060, sm_120)

Blackwell (CC 12.0) needs a CUDA 13 build. A `+cu126` wheel will report
`torch.cuda.is_available() == True` and then raise
`CUDA error: no kernel image is available for execution on the device` on the first op. The
installed `2.14.1+cu130` works.

```bash
# [unverified here — the working wheel is already installed]
uv pip install --index-url https://download.pytorch.org/whl/cu130 torch torchvision
```

Verify after installing (this exact script is what `is_cuda_executable()` does):

```python
# [verified] run with: uv run python -c "..." or .venv/Scripts/python.exe
import torch
print(torch.__version__, torch.version.cuda)
print("available:", torch.cuda.is_available())
print("name:", torch.cuda.get_device_name(0))
print("cc:", torch.cuda.get_device_capability(0))
print("executable:", (torch.zeros(1, device="cuda") + 1).item())
```

Expected on this machine:

```
2.14.1+cu130 13.0
available: True
name: NVIDIA GeForce RTX 5060 Laptop GPU
cc: (12, 0)
executable: 1.0
```

### 2.3 AMD NPU / DirectML (optional, partially unverified)

```bash
# [unverified here — already installed as onnxruntime 1.24.4 with DmlExecutionProvider]
uv pip install onnxruntime-directml
```

Then:

```bash
# [verified] provider list
.venv/Scripts/python.exe -c "import onnxruntime as ort; print(ort.get_available_providers())"
# -> ['DmlExecutionProvider', 'CPUExecutionProvider']
```

`VitisAIExecutionProvider` is **absent**. See [hardware/04_RYZEN_AI_NPU.md](hardware/04_RYZEN_AI_NPU.md)
for what that means and what would be needed.

> Warning: `onnxruntime-directml` and `onnxruntime` share the `onnxruntime` import name.
> Installing one can uninstall the other. Check `get_available_providers()` after any change.

---

## 3. Environment variables

The project sets these **at runtime** from `ResourceManager._apply_cpu_thread_policy`
(you do not need to set them yourself, but you should know they exist):

| Variable | Value set by code | Why |
|---|---|---|
| `OMP_NUM_THREADS` | 8 | OpenMP pools (LightGBM, some BLAS paths) |
| `OPENBLAS_NUM_THREADS` | 8 | NumPy/SciPy matmul |
| `MKL_NUM_THREADS` | 8 | if MKL is ever the backend |
| `VECLIB_MAXIMUM_THREADS` | 8 | macOS only, harmless |
| `NUMEXPR_NUM_THREADS` | 8 | numexpr |
| — | `torch.set_num_threads(8)` | PyTorch intra-op |

Optional, not used by the code: `CUDA_VISIBLE_DEVICES` to pin the GPU, `PYTHONHASHSEED` for
dict-order determinism (the code does not depend on it).

There is **no `.env` file and no API key**. Yahoo access needs no credentials.

---

## 4. Verification sequence

Run these in order; each should succeed before the next.

```bash
# [verified] 1. package imports and reports its version
uv run python -c "import indiafints; print(indiafints.__version__)"

# [verified] 2. every config parses
uv run python -c "from indiafints.data.preprocessing import load_yaml_config as L; [print(f, bool(L('configs/'+f))) for f in ['data.yaml','features.yaml','split.yaml','models.yaml','experiments.yaml']]"

# [verified] 3. the 68-test suite
uv run pytest tests/ -q

# [verified] 4. data files are present and shaped as documented
uv run python -c "import pandas as pd; [print(p, pd.read_parquet('data/processed/'+p).shape) for p in ['train_features_raw.parquet','validation_features_raw.parquet','test_features_raw.parquet']]"

# [verified] 5. torch sees the GPU
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability(0))"

# [verified] 6. the hardware probe
uv run python -c "from indiafints.hardware.hardware_detector import HardwareDetector as H; import json; print(json.dumps(H.detect_all().to_dict(), indent=2)[:800])"
```

If step 3 fails only on `test_ml_models.py::test_random_forest` with an import error mentioning
`_binning.pyd`, that is Windows SmartAppControl, not your code — see
[operations/05_TROUBLESHOOTING.md](operations/05_TROUBLESHOOTING.md) §2.

---

## 5. Pinning and upgrades

- `uv.lock` is committed. `uv sync` reproduces the resolved set; `uv pip install -e .` does not
  consult the lock in the same way and can drift.
- Ruff is configured in `pyproject.toml` (`line-length = 100`, `target-version = "py311"`,
  rules E/W/F/I/B/C4/UP).
- `requires-python = ">=3.11"` while the venv is 3.12.13 — both fine; `datetime.UTC` (used in
  `providers.py`) needs 3.11+.
- pandas 3.x copy-on-write is active. If you add feature code, avoid chained assignment
  (`df["a"][mask] = x`); use `.loc`.

---

## 6. Disk, memory, and time budget

| Item | Size / time |
|---|---|
| `.venv` | ~4.5 GB (torch + CUDA runtime dominate) |
| Raw + interim + processed data | < 6 MB total (parquet) |
| Figures | ~4 MB |
| Full test suite | 18–20 s (last recorded: `68 passed, 2 warnings in 18.50s`) |
| Phases 3–7 end to end (GPU) | ~2 minutes |
| Phases 3–7 end to end (CPU only) | ~8 minutes (PatchTST dominates) |
| Peak RSS during Phase 5 | ~2.1 GB |
| Peak VRAM during Phase 5 | 242 MB (PatchTST) |

Everything except the initial download fits comfortably in 16 GB RAM (R8).
