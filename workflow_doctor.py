"""Read-only preflight for ComfyUI API workflow exports. Python 3.10+; stdlib only."""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
from collections import deque
from pathlib import Path, PureWindowsPath
from typing import Any

VERSION = "0.1.0"
MAX_JSON = 16 * 1024 * 1024
MAX_HEADER = 16 * 1024 * 1024
MAX_NODES = 10_000
# Node classes from ComfyUI core. Unknown/custom nodes need an object_info snapshot.
LOADERS = {
    "CheckpointLoaderSimple": {"ckpt_name": ("models/checkpoints",)},
    "CheckpointLoader": {"ckpt_name": ("models/checkpoints",), "config_name": ("models/configs",)},
    "UNETLoader": {"unet_name": ("models/diffusion_models", "models/unet")},
    "CLIPLoader": {"clip_name": ("models/text_encoders", "models/clip")},
    "DualCLIPLoader": {"clip_name1": ("models/text_encoders", "models/clip"), "clip_name2": ("models/text_encoders", "models/clip")},
    "VAELoader": {"vae_name": ("models/vae",)},
    "LoraLoader": {"lora_name": ("models/loras",)},
    "LoraLoaderModelOnly": {"lora_name": ("models/loras",)},
    "ControlNetLoader": {"control_net_name": ("models/controlnet", "models/t2i_adapter")},
    "CLIPVisionLoader": {"clip_name": ("models/clip_vision",)},
    "UpscaleModelLoader": {"model_name": ("models/upscale_models",)},
    "ModelPatchLoader": {"name": ("models/model_patches",)},
    "LoadImage": {"image": ("input",)},
    "LoadImageMask": {"image": ("input",)},
}
LORA_CLASSES = {"LoraLoader", "LoraLoaderModelOnly"}
BASE_CLASSES = {"CheckpointLoaderSimple", "CheckpointLoader", "UNETLoader"}
FAMILY_PREFIXES = {
    "stable-diffusion-xl": "sdxl", "sdxl": "sdxl", "stable-diffusion-v1": "sd1",
    "sd1": "sd1", "stable-diffusion-v2": "sd2", "sd2": "sd2",
    "stable-diffusion-v3": "sd3", "sd3": "sd3",
    "flux.1": "flux1", "flux1": "flux1", "flux.2": "flux2", "flux2": "flux2",
}

def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result

def invalid_constant(_):
    raise ValueError("non-finite JSON number")

def decode_json(data: bytes) -> Any:
    return json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_pairs,
                      parse_constant=invalid_constant)

def read_json(path: Path) -> Any:
    with path.open("rb") as stream:
        data = stream.read(MAX_JSON + 1)
    if len(data) > MAX_JSON:
        raise ValueError("JSON exceeds size limit")
    return decode_json(data)

def safe_name(value: str) -> str:
    """Never follow user-controlled absolute, drive-relative, or traversal paths."""
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise ValueError("invalid filename")
    if any(ord(c) < 32 or ord(c) == 127 for c in value) or ":" in value:
        raise ValueError("unsafe filename")
    name = value.replace("\\", "/")
    if name.startswith("/") or PureWindowsPath(value).drive or any(
        p in ("", ".", "..") or p.rstrip(" .") != p for p in name.split("/")
    ):
        raise ValueError("unsafe filename")
    return name

def normalize(value: str) -> str:
    return value.replace("\\", "/")

def is_link(value: Any) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and isinstance(value[0], str) and type(value[1]) is int)

class HeaderScanLimitError(ValueError):
    """Declared header fits the file but exceeds the local scan budget."""

def safetensors_meta(path: Path) -> dict:
    """Inspect bounded metadata and data offsets; never deserialize tensors or pickle."""
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated safetensors header")
        length, = struct.unpack("<Q", prefix)
        size = path.stat().st_size
        if length < 2 or 8 + length > size:
            raise ValueError("invalid or truncated safetensors header")
        if length > MAX_HEADER:
            raise HeaderScanLimitError("header exceeds local scan limit")
        raw = stream.read(length)
        if len(raw) != length or not raw.startswith(b"{"):
            raise ValueError("invalid safetensors header")
        header = decode_json(raw)
        if not isinstance(header, dict):
            raise ValueError("invalid safetensors header")
        metadata = header.get("__metadata__", {})
        if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
            raise ValueError("invalid safetensors metadata")
        data_size = size - 8 - length
        offsets = []
        for key, record in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(record, dict):
                raise ValueError("invalid tensor entry")
            pair = record.get("data_offsets")
            if not (isinstance(pair, list) and len(pair) == 2
                    and all(type(v) is int for v in pair)
                    and 0 <= pair[0] <= pair[1] <= data_size):
                raise ValueError("invalid tensor byte range")
            offsets.append(tuple(pair))
        if not offsets:
            raise ValueError("no tensors")
        end = 0
        for a, b in sorted(offsets):
            if a != end:
                raise ValueError("noncontiguous tensor byte ranges")
            end = b
        if end != data_size:
            raise ValueError("unexpected trailing tensor data")
        return metadata

def family(meta: dict) -> str | None:
    arch = meta.get("modelspec.architecture", "").lower().strip()
    for prefix, value in FAMILY_PREFIXES.items():
        if arch == prefix or arch.startswith(prefix + "/") or arch.startswith(prefix + "-"):
            return value
    return None

def run(workflow: Any, root: Path, info: dict | None = None,
        available_gib: float | None = None, required_gib: float | None = None) -> dict:
    findings: list[dict] = []
    def add(level, code, node, field, message, fix):
        findings.append(dict(severity=level, code=code, node=node, field=field,
                             message=message, fix=fix))
    if not isinstance(workflow, dict) or "nodes" in workflow or "links" in workflow:
        raise ValueError("export the API workflow JSON, not the canvas workflow")
    if "prompt" in workflow and isinstance(workflow["prompt"], dict):
        workflow = workflow["prompt"]
    if not workflow or len(workflow) > MAX_NODES:
        raise ValueError("empty workflow or node limit exceeded")
    if not all(isinstance(k, str) and isinstance(v, dict) and
               isinstance(v.get("class_type"), str) and isinstance(v.get("inputs"), dict)
               for k, v in workflow.items()):
        raise ValueError("invalid ComfyUI API workflow")
    if info is not None and (not isinstance(info, dict) or not info or not all(
            isinstance(v, dict) and isinstance(v.get("input", {}), dict) for v in info.values())):
        raise ValueError("invalid or empty object_info snapshot")
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("ComfyUI root must be a directory")
    refs: dict[tuple[str, str], Path] = {}
    meta_cache: dict[Path, dict] = {}
    edges: dict[str, list[str]] = {node: [] for node in workflow}
    unknown = set()
    if info is None:
        add("WARN", "NODE_INVENTORY_UNKNOWN", None, None,
            "No object_info snapshot: custom-node/dependency availability is unverified.",
            "Export /object_info from your trusted running ComfyUI and use --object-info.")
    for node, value in workflow.items():
        cls, inputs = value["class_type"], value["inputs"]
        spec = info.get(cls) if info is not None else None
        if info is not None and spec is None:
            if cls not in unknown:
                add("ERROR", "MISSING_NODE", node, None,
                    "Node class not present in the supplied inventory.",
                    "Install a trusted compatible node or replace it; refresh inventory.")
                unknown.add(cls)
        if spec:
            req = spec.get("input", {}).get("required", {})
            opt = spec.get("input", {}).get("optional", {})
            if not isinstance(req, dict) or not isinstance(opt, dict):
                raise ValueError("invalid object_info input schema")
            for field in req.keys() - inputs.keys():
                add("ERROR", "REQUIRED_INPUT_MISSING", node, field,
                    "A required input is absent.", "Open the node and supply the input.")
            for field, v in inputs.items():
                s = req.get(field, opt.get(field))
                if isinstance(s, list) and s and isinstance(s[0], list) and isinstance(v, str):
                    choices = s[0]
                    if all(isinstance(x, str) for x in choices) and normalize(v) not in {normalize(x) for x in choices}:
                        add("ERROR", "ENUM_NOT_AVAILABLE", node, field,
                            "Selected value is not in the node inventory.",
                            "Select an available value; check model paths and snapshot freshness.")
        for field, v in inputs.items():
            if is_link(v):
                src, idx = v
                if src not in workflow or idx < 0:
                    add("ERROR", "BROKEN_LINK", node, field,
                        "Connection refers to a missing node or invalid output.",
                        "Reconnect the input to a valid output.")
                else:
                    edges[node].append(src)
                    srcspec = info.get(workflow[src]["class_type"], {}) if info is not None else {}
                    outs = srcspec.get("output")
                    if isinstance(outs, list) and idx >= len(outs):
                        add("ERROR", "BROKEN_LINK", node, field,
                            "Output index is outside the source node schema.",
                            "Reconnect the input.")
        for field, folders in LOADERS.get(cls, {}).items():
            v = inputs.get(field)
            if v is None or is_link(v):
                if v is None:
                    add("WARN", "REFERENCE_UNCHECKED", node, field,
                        "No literal asset name to check.", "Resolve the loader input before running.")
                else:
                    add("WARN", "DYNAMIC_REFERENCE", node, field,
                        "Asset name comes from another node.", "Check the resolved asset at runtime.")
                continue
            try:
                if not isinstance(v, str):
                    raise ValueError("invalid filename")
                # ComfyUI annotations on media refer to the output or temp folder.
                if folders == ("input",):
                    m = re.search(r"\s+\[(input|output|temp)\]$", v)
                    if m:
                        folders = (m.group(1),)
                        v = v[:m.start()]
                name = safe_name(v)
                paths = []
                escaped = False
                for folder in folders:
                    base = (root / folder).resolve()
                    # The tool only reads beneath the explicit ComfyUI root.
                    if not base.is_relative_to(root):
                        escaped = True
                        continue
                    path = base / name
                    resolved = path.resolve()
                    if not resolved.is_relative_to(base):
                        escaped = True
                        continue
                    if resolved.is_file():
                        paths.append(resolved)
                if escaped and not paths:
                    add("WARN", "EXTERNAL_PATH_UNCHECKED", node, field,
                        "A path resolves outside the selected root; no file was opened.",
                        "Check external model folders manually or use the node inventory.")
                    continue
                if not paths:
                    # External model paths may be configured; don't claim a definitive failure.
                    if folders[0].startswith("models/"):
                        add("WARN", "MODEL_NOT_IN_STANDARD_ROOT", node, field,
                            "Model was not found in the standard folders.",
                            "Check extra_model_paths.yaml or install the required trusted model.")
                    else:
                        add("ERROR", "INPUT_ASSET_MISSING", node, field,
                            "Input media was not found in the selected folder.",
                            "Restore or select the input media.")
                    continue
                if len(set(paths)) > 1:
                    add("WARN", "AMBIGUOUS_ASSET", node, field,
                        "Multiple standard folders contain the selected asset.",
                        "Confirm which model the server actually resolves.")
                    continue
                path = paths[0]
                refs[node, field] = path
                if path.suffix.lower() == ".safetensors":
                    if path not in meta_cache:
                        try:
                            meta_cache[path] = safetensors_meta(path)
                        except HeaderScanLimitError:
                            meta_cache[path] = {}
                            add("WARN", "SAFETENSORS_HEADER_UNCHECKED", node, field,
                                "Declared header fits the file but exceeds the local scan limit; contents are unverified.",
                                "Verify the model through trusted metadata or checksum before running.")
                        except (ValueError, OSError, UnicodeError, RecursionError):
                            meta_cache[path] = {}
                            add("ERROR", "SAFETENSORS_INVALID", node, field,
                                "Header or tensor ranges are invalid, incomplete, or inaccessible.",
                                "Verify the download and trusted checksum.")
                elif path.suffix.lower() in (".ckpt", ".pt", ".pth", ".pkl", ".bin"):
                    add("WARN", "UNSAFE_SERIALIZATION_UNCHECKED", node, field,
                        "Legacy model format was not opened.",
                        "Use a verified safetensors file when possible; never load untrusted pickle.")
            except (ValueError, OSError, RuntimeError):
                add("ERROR", "UNSAFE_ASSET_PATH", node, field,
                    "Asset path is invalid, inaccessible, or traverses a forbidden location.",
                    "Use a relative filename inside the standard folders.")
    # Detect cycles without recursion (large valid graphs should not crash).
    counts = {node: len(srcs) for node, srcs in edges.items()}
    dependents = {node: [] for node in edges}
    for node, srcs in edges.items():
        for src in srcs:
            dependents[src].append(node)
    ready = deque(n for n, count in counts.items() if count == 0)
    processed = 0
    while ready:
        node = ready.popleft()
        processed += 1
        for dep in dependents[node]:
            counts[dep] -= 1
            if counts[dep] == 0:
                ready.append(dep)
    if processed < len(edges):
        add("ERROR", "GRAPH_CYCLE", None, None, "Graph contains a cycle.", "Remove circular dependencies.")
    # Compare explicit architecture metadata only along the model socket.
    for node, value in workflow.items():
        if value["class_type"] not in LORA_CLASSES:
            continue
        lora = refs.get((node, "lora_name"))
        if lora is None:
            continue
        lf = family(meta_cache.get(lora, {}))
        upstream = node
        seen = set()
        bf = None
        while upstream not in seen and upstream in workflow:
            seen.add(upstream)
            src = workflow[upstream]
            if src["class_type"] in BASE_CLASSES:
                field = "unet_name" if src["class_type"] == "UNETLoader" else "ckpt_name"
                path = refs.get((upstream, field))
                bf = family(meta_cache.get(path, {}))
                break
            if src["class_type"] not in LORA_CLASSES:
                break
            link = src["inputs"].get("model")
            if not is_link(link) or link[1] != 0:
                break
            upstream = link[0]
        if lf and bf and lf != bf:
            add("ERROR", "LORA_FAMILY_MISMATCH", node, "lora_name",
                f"Explicit model families disagree ({lf} versus {bf}).",
                "Use a LoRA trained for the same base architecture.")
        elif not lf or not bf:
            add("WARN", "LORA_COMPATIBILITY_UNKNOWN", node, "lora_name",
                "Family metadata or a supported upstream model chain is missing.",
                "Check the model card and target architecture; do not assume compatibility.")
        else:
            add("INFO", "LORA_FAMILY_MATCH", node, "lora_name",
                "Declared architecture families match; tensor-level compatibility is unverified.",
                "Run a small controlled test on trusted weights.")
    if available_gib is not None or required_gib is not None:
        if available_gib is None or required_gib is None or not all(
            math.isfinite(x) and x >= 0 for x in (available_gib, required_gib)):
            raise ValueError("provide two non-negative finite memory budgets")
        if required_gib > available_gib:
            add("WARN", "MEMORY_BUDGET_SHORTFALL", None, None,
                f"Declared budget shortfall: {required_gib-available_gib:.2f} GiB.",
                "Reduce size/batch/context, unload idle models, or use another device.")
        else:
            add("INFO", "MEMORY_BUDGET_NOT_EXCEEDED", None, None,
                "The declared budget fits; peak runtime memory is unverified.",
                "Measure actual peak memory on a small run.")
    else:
        add("WARN", "MEMORY_UNCHECKED", None, None,
            "No measured available/required memory budget supplied.",
            "Provide --available-gib and --required-gib from trusted measurements.")
    return {"version": VERSION, "nodes": len(workflow), "checked_assets": len(refs),
            "errors": sum(x["severity"] == "ERROR" for x in findings),
            "warnings": sum(x["severity"] == "WARN" for x in findings),
            "findings": findings}

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workflow", type=Path, help="ComfyUI export (API format)")
    p.add_argument("--comfy-root", type=Path, required=True, help="ComfyUI root; standard folders only")
    p.add_argument("--object-info", type=Path, help="Trusted local /object_info JSON snapshot")
    p.add_argument("--available-gib", type=float)
    p.add_argument("--required-gib", type=float)
    p.add_argument("--json", action="store_true", help="Emit JSON; no prompt text or absolute paths")
    p.add_argument("--version", action="version", version=VERSION)
    args = p.parse_args(argv)
    try:
        report = run(read_json(args.workflow), args.comfy_root,
                     read_json(args.object_info) if args.object_info else None,
                     args.available_gib, args.required_gib)
    except (ValueError, OSError, UnicodeError, RecursionError):
        # Avoid printing local paths or workflow contents in error messages.
        if args.json:
            print(json.dumps({"version": VERSION, "error": "invalid or inaccessible input; check API format, file sizes and memory budgets"}))
        else:
            print("Invalid or inaccessible input; check API format, file sizes and memory budgets.")
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2))
    else:
        print(f"Workflow Doctor {VERSION} | {report['nodes']} nodes | {report['checked_assets']} assets | "
              f"{report['errors']} errors | {report['warnings']} warnings")
        for x in report["findings"]:
            # JSON escapes control characters from untrusted node IDs/field names.
            loc = json.dumps([x["node"], x["field"]], ensure_ascii=True)
            print(f"{x['severity']:5} {x['code']} {loc}: {x['message']}\n      Next: {x['fix']}")
        print("Preflight only; no guarantee of successful generation.")
    return int(report["errors"] > 0)

if __name__ == "__main__":
    raise SystemExit(main())
