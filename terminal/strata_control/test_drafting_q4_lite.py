import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import server
from strata_control import drafting


class Q4LiteDrafting(unittest.TestCase):
    def test_custom_pack_reaches_cuda_engine(self):
        vocab_options = ([], ["--mtp", "/model/mtp"], ["--mtp-draft-vocab", "/model/subset.bin"])
        for source in ("args", "user_args"):
            for vocab in vocab_options:
                with self.subTest(source=source, vocab=vocab):
                    cfg = {"arch": "qwen4exp", "model_name": "Qwen4-35B-A3B-Q4_K", "backend": "cuda",
                           "mtp": False, "args": [], "env": {"STRATA_DF2_HEAD": "native"}}
                    cfg[source] = ["--draft", "dflash2", "--draft-model", "/model/q4.pack", "--spec", "4", *vocab]
                    with mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_120"])):
                        args = server.engine_args(cfg, announce=False)
                    self.assertEqual(args.count("--draft"), 1)
                    self.assertEqual(args.count("--draft-model"), 1)
                    self.assertEqual(args.count("--spec"), 1)
                    self.assertEqual(args[args.index("--draft") + 1], "dflash2")
                    self.assertEqual(args[args.index("--draft-model") + 1], "/model/q4.pack")
                    self.assertEqual(args[args.index("--spec") + 1], "4")
                    self.assertEqual(args[args.index("--draft-fallback") + 1], "none")
                    if vocab:
                        self.assertEqual(args[args.index(vocab[0]) + 1], vocab[1])
                    else:
                        self.assertNotIn("--mtp", args)
                        self.assertNotIn("--mtp-draft-vocab", args)
                    self.assertIsNone(server.mtp_retry_args(cfg, None))
                    self.assertIsNone(server.nodraft_retry_args(cfg, None))

    def test_named_drafter_on_shape_engine_uses_pinned_pack_and_default_subset(self):
        with tempfile.TemporaryDirectory() as temp:
            subset = Path(temp) / "draft_vocab.bin"
            subset.write_bytes(bytes(4))
            cfg = {"exe": "component:strata-q4-lite", "drafting": "dflash2", "args": ["--draft-model", "q4.pack"]}
            with mock.patch.object(drafting, "shipped_vocab", return_value=subset):
                choice = drafting.apply(cfg, backend="cuda")
            self.assertEqual(choice.drafter, "dflash2")
            args = cfg["args"]
            self.assertEqual(args[args.index("--mtp-draft-vocab") + 1], str(subset))
            self.assertEqual(args[args.index("--draft-model") + 1], "q4.pack")
            self.assertGreaterEqual(int(args[args.index("--spec") + 1]), 2)

    def test_shape_engine_does_not_auto_select_flash_next_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = {"exe": "component:strata-q4-lite", "model_name": "Qwen4-35B-A3B", "args": []}
            choice = drafting.apply(cfg, backend="cuda", data_dir=temp)
            self.assertNotEqual(choice.drafter, "dflash2")
            self.assertNotIn("--draft-model", cfg["args"])

    def test_arch_only_config_uses_relative_pinned_pack_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            metadata = b"cfg hidden 2048\ncfg taps 19,23,27,31,35\nend\n"
            (Path(temp) / "q4.pack").write_bytes(struct.pack("<4sII", b"DF2P", 1, len(metadata)) + metadata)
            cfg = {"arch": "qwen4exp", "cwd": temp, "drafting": "dflash2", "args": ["--draft-model", "q4.pack"]}
            self.assertEqual(drafting.apply(cfg, backend="cuda").drafter, "dflash2")
            self.assertEqual(cfg["args"][cfg["args"].index("--draft-model") + 1], "q4.pack")

    def test_switch_away_from_pinned_drafter(self):
        for mode in ("off", "mtp"):
            with self.subTest(mode=mode):
                cfg = {"geometry": "q4_lite", "drafting": mode,
                       "args": ["--draft", "dflash2", "--draft-model", "q4.pack", "--mtp", "rt"]}
                self.assertEqual(drafting.apply(cfg, backend="cuda").drafter, mode)
                self.assertNotIn("--draft-model", cfg["args"])
                self.assertNotIn("--draft", cfg["args"])
                self.assertEqual("--mtp" in cfg["args"], mode == "mtp")


if __name__ == "__main__":
    unittest.main()
