# ComfyUI Workflow Doctor 🩺

![ComfyUI Workflow Doctor: offline, read-only workflow preflight. The synthetic demo detects two errors and two warnings.](docs/assets/hero.svg)

**Catch local creative-workflow problems before spending GPU time.**

A small, offline, read-only Python preflight for ComfyUI API-format workflow exports. No PyTorch, no GPU, no custom-node imports, no generation, no network calls. No third-party dependencies.

[日本語](README.ja.md)

## Try it now

Requires Python 3.10+. Run the model-free demo (temporary synthetic files are removed automatically):

```sh
python examples/demo.py
```

Typical report: missing reference image, explicit SDXL vs SD1 LoRA mismatch, and a declared memory-budget shortfall. The demo intentionally finds blockers.

## Check a real workflow

In ComfyUI, choose **Export (API)**, not Save (canvas format). Use the local ComfyUI root containing `models/` and `input/`. On macOS use `python3` if your command is named that; on Windows `py -3` or `python`.

```sh
python workflow_doctor.py workflow_api.json --comfy-root /path/to/ComfyUI
```

Optional inventory snapshot: when your own trusted ComfyUI instance is already running on loopback, obtain its `/object_info` JSON through a separate local request (example below); this tool does not start or contact it.

```sh
curl --noproxy '*' http://127.0.0.1:8188/object_info -o object_info.json
python workflow_doctor.py workflow_api.json --comfy-root /path/to/ComfyUI --object-info object_info.json --available-gib 8 --required-gib 10 --json
```

Provide measured memory values from the actual device and workflow, not total VRAM. Windows paths containing spaces must be quoted.

### What gets checked

| Check | Evidence | Result |
|---|---|---|
| Missing classes, required inputs, enum selections | supplied local `object_info` | error when absent; inventory is only a snapshot |
| Model / input media references | standard configured folder layout under explicit root | missing input = error; missing standard-model path = warning (custom roots may exist) |
| Corrupt or truncated safetensors | bounded JSON header, tensor byte ranges | error; not a checksum or full tensor validation |
| LoRA vs base model family | **explicit** `modelspec.architecture` metadata and known model-chain links | mismatch = error; unknown metadata = warning |
| Broken links and graph cycles | API graph and optional schema | error |
| VRAM / unified memory | caller-supplied measured budget | advisory; not a peak-memory estimator |

No names of selected assets, prompts, absolute file paths, tokens or full model headers are printed; the report includes node IDs and input field names to help locate problems. Review any report before publicly sharing it.

Exit codes: `0` no detected errors (warnings may remain), `1` detected blockers, `2` invalid/inaccessible inputs. A 0 is not a runtime success certificate.

## Scope and limitations

- API-format JSON only, including a `{"prompt": ...}` envelope. This is a **standalone CLI**, not a ComfyUI custom node or automatic queue gate yet.
- Standard loader classes are explicitly enumerated. Dynamic/custom loaders, node plugins' Python dependencies, extra model path configuration, tensor shapes, model hashes and GPU runtime support are not fully validated. External symlink targets are not opened. A stale object_info snapshot may disagree with current ComfyUI.
- No model deserialization, installs, API submissions, or automatic fixes. Model names in workflows do not prove model identity. Safetensors header scan is bounded at 16 MiB; a declared larger header that fits the file is warned as unverified (not certified valid), while a truncated header is an error. Large headers need manual review.
- Existing tools such as ComfyUI's official validation and template requirement view overlap with basic checks. The intended niche is offline file / metadata checks, explicit LoRA family evidence, memory-budget advice, and reproducible negative cases.
- Independent from and not endorsed by Comfy-Org. No model weights or personal workflows are included.

## Development

```sh
python -m unittest discover -s tests -v
python examples/demo.py
```

Tests use synthetic tiny headers and files; never run model inference. Planned next iteration: an opt-in pre-queue UI using the same rules, tested against supported ComfyUI versions.

References: [ComfyUI API export](https://docs.comfy.org/development/api-development/workflow-api-format), [ComfyUI standard folder registry](https://github.com/Comfy-Org/ComfyUI/blob/master/folder_paths.py), [safetensors specification](https://github.com/huggingface/safetensors).

MIT license. Initial preview; see [test evidence](TESTING.md).
