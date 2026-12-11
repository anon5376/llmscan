"""Non-weight identifier channels: every planted channel is seen, removed, and harmless to the tensors."""

import json
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from helpers import gguf_float, tiny_llama, write_gguf, write_safetensors
from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.watermark.forensics import plant, st_layout, textfiles, values
from llmscan.watermark.forensics.common import identifiers


def model_dir(root: Path, name: str = "m", tied: bool = False) -> Path:
    d = root / name
    d.mkdir()
    t = tiny_llama(np.random.default_rng(0))
    z = np.zeros((4, 8), np.float32)
    t["model.layers.0.self_attn.k_proj.weight"] = ("BF16", z)  # exact zeros give the zero-sign channel capacity
    if tied:
        t["lm_head.weight"] = t["model.embed_tokens.weight"]
    write_safetensors(d / "model.safetensors", t)
    (d / "config.json").write_text(json.dumps({"model_type": "llama", "vocab_size": 32, "hidden_size": 8,
                                               "tie_word_embeddings": tied, "architectures": ["LlamaForCausalLM"]}, indent=2) + "\n")
    (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
                                                         "eos_token": "</s>"}, indent=2) + "\n")
    return d


def run(name, **params):
    return ops.run(name, params)


def states(result, channel):
    return [f["state"] for f in result["findings"] if f["channel"] == channel]


class Scan(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.src = model_dir(self.tmp)

    def test_operations_are_registered_and_experimental(self):
        names = {o.name: o for o in ops.all_operations()}
        for n in ("scan", "diff", "scrub", "verify", "plant", "permute_units", "canonical_units"):
            self.assertTrue(names[f"watermark.forensics.{n}"].experimental)

    def test_reference_layout_is_canonical_after_scrub(self):
        out = run("watermark.forensics.scrub", model=str(self.src), out=str(self.tmp / "o"), level="standard", verify="no")
        self.assertTrue(out["verification"]["functionally_identical"])
        again = run("watermark.forensics.scan", model=str(self.tmp / "o"), all=True)
        for f in again["findings"]:
            if f["channel"].startswith(("safetensors.", "json.", "files.timestamps")):
                self.assertEqual(f["state"], "canonical", f)
        self.assertNotEqual(again["evidence"]["verdict"], "watermark-evidence")

    def test_every_planted_channel_is_found_by_diff_and_removed_by_scrub(self):
        ref = self.tmp / "ref"
        run("watermark.forensics.scrub", model=str(self.src), out=str(ref), verify="no")
        before = {p.name: p.read_bytes() for p in self.src.iterdir()}
        for ch in plant.ST_CHANNELS + plant.DIR_CHANNELS:
            if ch in ("tied_head", "unknown_json_key"):
                continue
            with self.subTest(channel=ch):
                marked, clean = self.tmp / f"p-{ch}", self.tmp / f"s-{ch}"
                run("watermark.forensics.plant", model=str(self.src), out=str(marked), channel=ch, identifier="alice")
                d = run("watermark.forensics.diff", models=[str(self.src), str(marked)])
                self.assertFalse(d["identical"], ch)
                if ch == "timestamps":  # reported, but any copy changes them, so they are not evidence (review R4)
                    self.assertEqual((d["environment_channels"], d["evidence"]["verdict"]), (["files.timestamps"], "no-evidence"))
                else:
                    self.assertEqual(d["evidence"]["verdict"], "watermark-evidence")
                v = run("watermark.forensics.verify", a=str(self.src), b=str(marked), run="no")
                # a new comment tag can change rendering, so without running the template it is not called identical
                self.assertEqual(v["functionally_identical"], ch != "template_comment", (ch, v))
                level = "strict" if ch == "zero_sign" else "standard"
                target = ref
                if level == "strict":
                    target = self.tmp / "ref-strict"
                    if not target.exists():
                        run("watermark.forensics.scrub", model=str(self.src), out=str(target), level="strict", verify="no")
                s = run("watermark.forensics.scrub", model=str(marked), out=str(clean), level=level, verify="no")
                self.assertTrue(s["verification"]["functionally_identical"])
                got = {p.name: p.read_bytes() for p in clean.iterdir()}
                if ch == "template_comment":  # the emptied comment tag stays; its content is gone
                    self.assertIn(b"{#- -#}{% for", got.pop("tokenizer_config.json"))
                    got["tokenizer_config.json"] = (target / "tokenizer_config.json").read_bytes()
                self.assertEqual(got, {p.name: p.read_bytes() for p in target.iterdir()}, ch)
                self.assertEqual({p.stat().st_mtime_ns for p in clean.iterdir()}, {315532800 * 10**9})
        self.assertEqual({p.name: p.read_bytes() for p in self.src.iterdir()}, before)  # the source is never touched

    def test_different_identifiers_give_different_copies(self):
        a, b = self.tmp / "a", self.tmp / "b"
        run("watermark.forensics.plant", model=str(self.src), out=str(a), channel="tensor_order", identifier="alice")
        run("watermark.forensics.plant", model=str(self.src), out=str(b), channel="tensor_order", identifier="bob")
        d = run("watermark.forensics.diff", models=[str(a), str(b)])
        self.assertIn("model.safetensors|safetensors.tensor_order", d["channels"])
        self.assertEqual(d["tensors"], [])

    def test_anomalous_forms_give_watermark_evidence_and_ordinary_ones_do_not(self):
        self.assertEqual(run("watermark.forensics.scan", model=str(self.src))["evidence"]["verdict"], "insufficient-evidence")
        for ch, channel in (("header_padding", "safetensors.header.padding"), ("json_whitespace", "json.whitespace"), ("extra_file", "files.hidden")):
            out = self.tmp / f"x-{ch}"
            run("watermark.forensics.plant", model=str(self.src), out=str(out), channel=ch, identifier="a-long-identifier")
            r = run("watermark.forensics.scan", model=str(out))
            self.assertIn("anomalous", states(r, channel), ch)
            self.assertEqual(r["evidence"]["verdict"], "watermark-evidence")

    def test_value_change_is_not_functionally_identical(self):
        t = tiny_llama(np.random.default_rng(0))
        other = self.tmp / "other.safetensors"
        name = "model.norm.weight"
        t2 = dict(t)
        t2[name] = ("BF16", t[name][1] + 1)
        write_safetensors(self.tmp / "one.safetensors", t)
        write_safetensors(other, t2)
        v = run("watermark.forensics.verify", a=str(self.tmp / "one.safetensors"), b=str(other), run="no")
        self.assertFalse(v["functionally_identical"])
        self.assertEqual(v["tensors"]["values_differ"], [name])

    def test_nan_payload_and_zero_sign(self):
        bits = np.array([0x7FC00000, 0x7FC00123, 0xFFC00001, 0x80000000, 0, 0x3F800000], "<u4")
        s = values.bit_stats([bits.tobytes()], "F32")
        self.assertEqual((s["nan"], s["nan_noncanonical"], s["neg_zero"], s["pos_zero"]), (3, 2, 1, 1))
        fixed = np.frombuffer(values.canonicalize_bits(bits.tobytes(), "F32", True, True), "<u4")
        self.assertEqual(list(fixed), [0x7FC00000, 0x7FC00000, 0x7FC00000, 0, 0, 0x3F800000])
        self.assertIsNone(values.canonicalize_bits(fixed.tobytes(), "F32", True, True))
        f = self.tmp / "nan.safetensors"
        write_safetensors(f, {"w": ("F32", bits.view("<f4"))})
        r = run("watermark.forensics.scan", model=str(f))
        self.assertEqual(states(r, "values.nan_payload"), ["anomalous"])
        self.assertIn("w", r["evidence"]["localization"])
        out = run("watermark.forensics.scrub", model=str(f), out=str(self.tmp / "nan-clean.safetensors"), level="strict", verify="no")
        self.assertEqual(out["changed_tensors"], ["w"])
        self.assertTrue(out["verification"]["functionally_identical"])
        self.assertEqual(out["verification"]["tensors"]["bits_differ_values_equal"], ["w"])

    def test_tied_head_channel(self):
        d = model_dir(self.tmp, "tied", tied=True)
        r = run("watermark.forensics.scan", model=str(d), all=True)
        self.assertEqual(states(r, "values.ignored_tensor"), ["canonical"])
        run("watermark.forensics.plant", model=str(d), out=str(self.tmp / "tied-marked"), channel="tied_head", identifier="alice")
        r = run("watermark.forensics.scan", model=str(self.tmp / "tied-marked"))
        self.assertEqual(states(r, "values.ignored_tensor"), ["anomalous"])

    def test_refuses_to_overwrite(self):
        with self.assertRaises(ops.OperationError):
            run("watermark.forensics.scrub", model=str(self.src), out=str(self.src))
        with self.assertRaises(ops.OperationError):
            run("watermark.forensics.plant", model=str(self.src), out=str(self.src), channel="metadata")

    def test_archives_and_download_records(self):
        z = self.src / "pytorch_model.bin"
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("archive/data.pkl", b"\x80\x02}q\x00.")
            f.writestr("archive/.data/serialization_id", "0636457737946401051300000026688448848563")
        rec = self.src / ".cache" / "huggingface" / "download"
        rec.mkdir(parents=True)
        (rec / "config.json.metadata").write_text("93efa2f097d58c2a74874c7e644dbc9b0cee75a2\netag\n1700000000.123\n")
        r = run("watermark.forensics.scan", model=str(self.src))
        chans = {f["channel"] for f in r["findings"]}
        self.assertTrue({"pytorch_zip.serialization_id", "zip.member_times", "download.records", "files.pickle-weights"} <= chans)
        out = run("watermark.forensics.scrub", model=str(self.src), out=str(self.tmp / "clean"), verify="no")
        self.assertEqual(sorted(out["left_out"]), [".cache/huggingface/download/config.json.metadata", "pytorch_model.bin"])

    def test_identifier_patterns_and_json_helpers(self):
        kinds = {k for k, _ in identifiers("id 123e4567-e89b-12d3-a456-426614174000 mail a@b.org zero\u200bwidth")}
        self.assertTrue({"uuid", "email", "invisible-characters"} <= kinds)
        obj, dups = textfiles.parse('{"a": 1, "a": 2, "b": {"c": 1, "c": 1}}')
        self.assertEqual((obj["a"], dups), (2, 2))
        self.assertEqual(textfiles.canonical_json({"b": 1, "a": {"z": "p", "y": "q"}}), '{\n  "a": {\n    "y": "q",\n    "z": "p"\n  },\n  "b": 1\n}\n')
        self.assertEqual(list(textfiles.sort_keys({"b": 0, "a": 1})), ["b", "a"])  # vocabularies sort by id

    def test_template_comments_are_emptied_and_markers_kept(self):
        from llmscan.watermark.forensics.scrub import scrub_template
        self.assertEqual(scrub_template("a {#- id 123 -#} b{# x #}c{#- y #}{# z -#}{#+ q +#}"), "a {#- -#} b{##}c{#-#}{# -#}{#+ +#}")
        self.assertEqual(scrub_template("{% if x %}no comments{% endif %}"), "{% if x %}no comments{% endif %}")

    def test_canonical_header_matches_reference_rules(self):
        f = self.src / "model.safetensors"
        from llmscan.safetensors_io import read_header
        infos = st_layout.canonical_order(list(read_header(f).values()))
        self.assertEqual([t.name for t in infos], sorted(t.name for t in infos))  # one dtype: by name
        raw = st_layout.canonical_header(infos, {"format": "pt"})
        self.assertEqual(len(raw) % 8, 0)
        self.assertTrue(raw.startswith(b'{"__metadata__":{"format":"pt"},'))


class GGUF(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.src = self.tmp / "m.gguf"
        rng = np.random.default_rng(0)
        tensors = {f"blk.{i}.w": ("F32", (3, 5), rng.standard_normal((3, 5)).astype("<f4").tobytes()) for i in range(4)}
        write_gguf(self.src, tensors, [("general.architecture", 8, "llama"), ("general.name", 8, "demo"),
                                       ("llama.block_count", 4, 4), ("tokenizer.ggml.model", 8, "gpt2")])

    def test_plant_scan_scrub(self):
        ref = self.tmp / "ref.gguf"
        out = run("watermark.forensics.scrub", model=str(self.src), out=str(ref), verify="no")
        self.assertTrue(out["verification"]["functionally_identical"])
        self.assertEqual(out["actions"]["m.gguf"]["dropped_fields"], ["general.name"])
        with open_checkpoint(self.src) as a, open_checkpoint(ref) as b:
            for n in a.tensors:
                np.testing.assert_array_equal(a.to_float32(n), b.to_float32(n))
        for ch in plant.GGUF_CHANNELS:
            with self.subTest(channel=ch):
                marked, clean = self.tmp / f"p-{ch}.gguf", self.tmp / f"s-{ch}.gguf"
                run("watermark.forensics.plant", model=str(self.src), out=str(marked), channel=ch, identifier="alice")
                self.assertFalse(run("watermark.forensics.diff", models=[str(self.src), str(marked)])["identical"])
                self.assertTrue(run("watermark.forensics.verify", a=str(self.src), b=str(marked), run="no")["functionally_identical"])
                run("watermark.forensics.scrub", model=str(marked), out=str(clean), verify="no")
                self.assertEqual(clean.read_bytes(), ref.read_bytes())
        r = run("watermark.forensics.scan", model=str(self.tmp / "p-gguf_trailing.gguf"))
        self.assertEqual(states(r, "gguf.padding"), ["anomalous"])
        r = run("watermark.forensics.scan", model=str(self.tmp / "p-gguf_padding.gguf"))
        self.assertEqual(states(r, "gguf.padding"), ["anomalous"])

    def test_changed_tensor_is_detected(self):
        other = self.tmp / "o.gguf"
        data = bytearray(self.src.read_bytes())
        data[-10] ^= 1
        other.write_bytes(bytes(data))
        v = run("watermark.forensics.verify", a=str(self.src), b=str(other), run="no")
        self.assertFalse(v["functionally_identical"])
        self.assertEqual(v["tensors"]["tensors_differ"], ["blk.3.w"])


class Symmetry(unittest.TestCase):
    def test_relabelled_copies_become_identical(self):
        tmp = Path(tempfile.mkdtemp())
        src = tmp / "m.safetensors"
        write_safetensors(src, tiny_llama(np.random.default_rng(1), d=16, ff=32, vocab=64))
        for who in ("alice", "bob"):
            run("watermark.forensics.permute_units", model=str(src), out=str(tmp / f"{who}.safetensors"), identifier=who, verify="no")
            run("watermark.forensics.canonical_units", model=str(tmp / f"{who}.safetensors"), out=str(tmp / f"{who}-c.safetensors"), verify="no")
        run("watermark.forensics.canonical_units", model=str(src), out=str(tmp / "src-c.safetensors"), verify="no")
        a, b, c = ((tmp / f"{n}-c.safetensors").read_bytes() for n in ("alice", "bob", "src"))
        self.assertNotEqual((tmp / "alice.safetensors").read_bytes(), (tmp / "bob.safetensors").read_bytes())
        self.assertEqual(a, b)
        self.assertEqual(a, c)
        # the relabelling preserves the function: down @ (gate * up) is unchanged up to summation order
        x = np.random.default_rng(2).standard_normal(16).astype(np.float32)

        def mlp(path):
            with open_checkpoint(path) as ck:
                p = "model.layers.0.mlp."
                g, u, d = (ck.to_float32(p + n + ".weight").astype(np.float64) for n in ("gate_proj", "up_proj", "down_proj"))
            return d @ (np.tanh(g @ x) * (u @ x))
        np.testing.assert_allclose(mlp(src), mlp(tmp / "alice.safetensors"), rtol=1e-12)
        loc = run("watermark.collusion.localize", models=[str(tmp / "alice.safetensors"), str(tmp / "bob.safetensors")])
        self.assertEqual(len(loc["permuted_tensors"]), 6)


if __name__ == "__main__":
    unittest.main()
