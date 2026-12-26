# Initial preview: local verification

Date: 2026-12-27 (JST). Tests use synthetic workflow JSON, one-byte synthetic safetensors payloads and temporary folders. No real weights are bundled or loaded.

| Environment | Python | Result |
|---|---|---|
| macOS, Apple M1 Max | 3.15.3 | 25 passed |
| macOS, Apple M1 Max | 3.12.12 | 25 passed |
| Windows, RTX 4070 Ti SUPER | 3.13.12 | 24 passed, 1 skipped (symlink creation not permitted) |

The same CLI demo reported the missing image, explicit SD1 vs SDXL LoRA family mismatch, and 4 GiB declared memory shortfall on both machines. The portable source ZIP transferred to Windows matched SHA-256 `8e9bcbdbe906ea78abbe121ac75973011a418325e7fb1a85e1146d01c579e133`. The public tree changes README and CI pinning only; the scanner and tests are unchanged.

Not verified: live ComfyUI queue execution, real generated images, custom node import/version matrix, actual GPU peak estimates, external extra-model paths, Windows symlink escape negative case, and full tensor compatibility. No claim of production readiness.

The CI matrix is defined for macOS/Windows/Linux and Python 3.10/3.12; CI status must be checked separately.
