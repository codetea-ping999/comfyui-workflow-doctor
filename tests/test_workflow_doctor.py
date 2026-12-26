import contextlib
import io
import json
import os
import struct
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

import workflow_doctor as wd

def tensor(path, architecture, bad=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"__metadata__": {"modelspec.architecture": architecture},
                         "sample": {"dtype":"U8","shape":[1],"data_offsets":[0, 2 if bad else 1]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"x")

def inventory(*classes):
    return {c: {"input":{"required":{}}, "output":["MODEL","CLIP","VAE"]} for c in classes}

class DoctorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        tensor(self.root/"models/checkpoints/base.safetensors", "stable-diffusion-xl-v1-base")
        tensor(self.root/"models/loras/good.safetensors", "stable-diffusion-xl-v1/lora")
        tensor(self.root/"models/loras/bad.safetensors", "stable-diffusion-v1/lora")
        (self.root/"input").mkdir()
        (self.root/"input/ref.png").write_bytes(b"synthetic asset, existence only")
        self.wf = {
            "1":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"base.safetensors"}},
            "2":{"class_type":"LoraLoader","inputs":{"model":["1",0],"lora_name":"good.safetensors"}},
            "3":{"class_type":"LoadImage","inputs":{"image":"ref.png"}},
        }
        self.info=inventory("CheckpointLoaderSimple","LoraLoader","LoadImage")
    def tearDown(self):
        self.temp.cleanup()
    def run_report(self, **kw):
        return wd.run(self.wf, self.root, self.info, **kw)
    def codes(self, **kw):
        return {x["code"] for x in self.run_report(**kw)["findings"]}
    def test_good(self):
        r=self.run_report(available_gib=8,required_gib=7)
        self.assertEqual((r["errors"],r["warnings"],r["checked_assets"]),(0,0,3))
        self.assertIn("LORA_FAMILY_MATCH",{x["code"] for x in r["findings"]})
    def test_mismatch(self):
        self.wf["2"]["inputs"]["lora_name"]="bad.safetensors"
        self.assertIn("LORA_FAMILY_MISMATCH", self.codes())
        self.assertEqual(self.run_report()["errors"],1)
    def test_unknown_metadata(self):
        tensor(self.root/"models/loras/good.safetensors","unknown")
        self.assertIn("LORA_COMPATIBILITY_UNKNOWN", self.codes())
    def test_missing_image(self):
        self.wf["3"]["inputs"]["image"]="missing.png"
        self.assertIn("INPUT_ASSET_MISSING",self.codes())
    def test_missing_model_standard_root(self):
        self.wf["1"]["inputs"]["ckpt_name"]="missing.safetensors"
        self.assertIn("MODEL_NOT_IN_STANDARD_ROOT",self.codes())
        self.assertEqual(self.run_report()["errors"],0)
    def test_inventory_missing_node(self):
        self.info.pop("LoraLoader")
        self.assertIn("MISSING_NODE",self.codes())
    def test_no_inventory(self):
        self.info=None
        self.assertIn("NODE_INVENTORY_UNKNOWN",self.codes())
    def test_inventory_enum(self):
        self.info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"]=[["other.safetensors"]]
        self.assertIn("ENUM_NOT_AVAILABLE",self.codes())
    def test_required_input(self):
        self.info["LoraLoader"]["input"]["required"]["strength_model"]=["FLOAT"]
        self.assertIn("REQUIRED_INPUT_MISSING",self.codes())
    def test_broken_link(self):
        self.wf["2"]["inputs"]["model"]=["404",0]
        self.assertIn("BROKEN_LINK",self.codes())
    def test_invalid_output_index(self):
        self.wf["2"]["inputs"]["model"]=["1",99]
        self.assertIn("BROKEN_LINK",self.codes())
    def test_cycle(self):
        self.wf["1"]["inputs"]["extra"]=["2",0]
        self.assertIn("GRAPH_CYCLE",self.codes())
    def test_path_traversal(self):
        for v in ("../../secret","..\\secret","C:\\secret","C:secret","/secret","\\\\host\\share","foo:bar","a/./b","a//b","a/.. /b","a\x00b"):
            with self.subTest(v=v):
                self.wf["3"]["inputs"]["image"]=v
                self.assertIn("UNSAFE_ASSET_PATH", self.codes())
    def test_nested_windows_separator(self):
        p=self.root/"input/sub/ref.png"; p.parent.mkdir(); p.write_bytes(b"x")
        self.wf["3"]["inputs"]["image"]="sub\\ref.png"
        self.assertEqual(self.run_report()["errors"],0)
    def test_annotations(self):
        p=self.root/"output/ref.png"; p.parent.mkdir(); p.write_bytes(b"x")
        self.wf["3"]["inputs"]["image"]="ref.png [output]"
        self.assertEqual(self.run_report()["errors"],0)
    def test_external_symlink(self):
        with tempfile.TemporaryDirectory() as outside:
            p=Path(outside)/"secret.png"; p.write_bytes(b"x")
            try:
                (self.root/"input/link.png").symlink_to(p)
            except (OSError,NotImplementedError):
                self.skipTest("symlink creation not permitted")
            self.wf["3"]["inputs"]["image"]="link.png"
            self.assertIn("EXTERNAL_PATH_UNCHECKED",self.codes())
    def test_bad_tensor(self):
        tensor(self.root/"models/loras/good.safetensors","sdxl",True)
        self.assertIn("SAFETENSORS_INVALID",self.codes())
    def test_truncated_oversized_header_remains_invalid(self):
        (self.root/"models/loras/good.safetensors").write_bytes(struct.pack("<Q", wd.MAX_HEADER+1))
        self.assertIn("SAFETENSORS_INVALID",self.codes())
    def test_header_over_scan_limit_is_unverified_not_invalid(self):
        path=self.root/"models/loras/good.safetensors"
        header=json.dumps({"__metadata__": {"modelspec.architecture": "stable-diffusion-xl-v1/lora",
                                             "synthetic.padding": "x"*512},
                           "sample": {"dtype":"U8","shape":[1],"data_offsets":[0,1]}}).encode()
        path.write_bytes(struct.pack("<Q",len(header))+header+b"x")
        # Exercise the same branch without allocating a real 16 MiB header.
        with patch.object(wd,"MAX_HEADER",256):
            report=self.run_report(available_gib=8,required_gib=7)
        self.assertEqual(report["errors"],0)
        self.assertEqual(report["warnings"],2)
        findings={x["code"]: x for x in report["findings"]}
        self.assertEqual(findings["SAFETENSORS_HEADER_UNCHECKED"]["severity"],"WARN")
        self.assertIn("LORA_COMPATIBILITY_UNKNOWN",findings)
        self.assertNotIn("LORA_FAMILY_MATCH",findings)
        self.assertNotIn("SAFETENSORS_INVALID",findings)
    def test_header_scan_limit_does_not_read_header(self):
        path=MagicMock()
        stream=MagicMock()
        path.open.return_value.__enter__.return_value=stream
        stream.read.return_value=struct.pack("<Q",257)
        path.stat.return_value.st_size=8+257+1
        with patch.object(wd,"MAX_HEADER",256):
            with self.assertRaises(wd.HeaderScanLimitError):
                wd.safetensors_meta(path)
        stream.read.assert_called_once_with(8)
    def test_pickle_not_read(self):
        path=self.root/"models/checkpoints/unsafe.ckpt"; path.write_bytes(b"not unpickled")
        self.wf["1"]["inputs"]["ckpt_name"]="unsafe.ckpt"
        self.assertIn("UNSAFE_SERIALIZATION_UNCHECKED",self.codes())
    def test_budget(self):
        self.assertIn("MEMORY_BUDGET_SHORTFALL",self.codes(available_gib=2,required_gib=3))
    def test_bad_budget(self):
        for a,b in ((None,2),(float("nan"),2),(-1,2)):
            with self.assertRaises(ValueError):
                self.run_report(available_gib=a,required_gib=b)
    def test_canvas_rejected(self):
        with self.assertRaises(ValueError):
            wd.run({"nodes":[],"links":[]},self.root)
    def test_prompt_wrapper(self):
        self.assertEqual(wd.run({"prompt":self.wf},self.root,self.info)["nodes"],3)
    def test_duplicate_keys_and_nan(self):
        for sample in (b'{"a":1,"a":2}', b'{"x":NaN}'):
            with self.assertRaises(ValueError):
                wd.decode_json(sample)
    def test_cli_json_and_exit(self):
        p=self.root/"workflow.json"; p.write_text(json.dumps(self.wf), encoding="utf-8")
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            rc=wd.main([str(p),"--comfy-root",str(self.root),"--json"])
        self.assertEqual(rc,0)
        self.assertEqual(json.loads(stream.getvalue())["checked_assets"],3)
        self.assertNotIn(str(self.root),stream.getvalue())
        self.assertNotIn("base.safetensors",stream.getvalue())
        self.wf["3"]["inputs"]["image"]="missing.png"; p.write_text(json.dumps(self.wf))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(wd.main([str(p),"--comfy-root",str(self.root)]),1)
        p.write_text("bad json")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(wd.main([str(p),"--comfy-root",str(self.root)]),2)

if __name__ == "__main__":
    unittest.main()
