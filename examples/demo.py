"""Create a temporary, model-free demo and run the public CLI."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

def asset(path, family):
    path.parent.mkdir(parents=True, exist_ok=True)
    h = json.dumps({"__metadata__":{"modelspec.architecture":family},
                    "synthetic":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}).encode()
    path.write_bytes(struct.pack("<Q",len(h))+h+b"x")

with tempfile.TemporaryDirectory(prefix="workflow-doctor-demo-") as tmp:
    root = Path(tmp)
    asset(root/"models/checkpoints/demo.safetensors", "stable-diffusion-xl-v1-base")
    asset(root/"models/loras/demo.safetensors", "stable-diffusion-v1/lora")
    wf = {"1":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"demo.safetensors"}},
          "2":{"class_type":"LoraLoader","inputs":{"model":["1",0],"lora_name":"demo.safetensors"}},
          "3":{"class_type":"LoadImage","inputs":{"image":"missing.png"}}}
    p=root/"workflow.json"; p.write_text(json.dumps(wf),encoding="utf-8")
    cmd=[sys.executable, str(Path(__file__).resolve().parents[1]/"workflow_doctor.py"),str(p),
         "--comfy-root",str(root),"--available-gib","2","--required-gib","6"]
    result=subprocess.run(cmd,check=False)
    if result.returncode != 1:
        raise SystemExit("Demo did not detect expected blockers")
