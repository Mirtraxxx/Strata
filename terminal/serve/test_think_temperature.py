"""Focused coverage for split thinking temperature in config and GEN key generation."""
from __future__ import annotations

import math
import unittest

from serve import runconfig
from serve.server import StrataEngine
from serve.server_parts.http_api import check_request_sampling, sampling_defaults_from_config


class SamplingKeys(unittest.TestCase):
    def test_forwards_only_with_positive_base_and_thinking_temperatures(self):
        keys = StrataEngine.sampling_keys({"temperature": 0.6, "thinking_temperature": 0.9})
        self.assertIn("temperature=0.6", keys)
        self.assertIn("think_temperature=0.9", keys)
        self.assertNotIn("think_temperature", StrataEngine.sampling_keys(
            {"temperature": 0, "thinking_temperature": 0.9}))
        self.assertNotIn("think_temperature", StrataEngine.sampling_keys(
            {"temperature": 0.6, "thinking_temperature": 0}))
        self.assertNotIn("think_temperature", StrataEngine.sampling_keys(
            {"temperature": 0.6, "thinking_temperature": -0.1}))
        self.assertNotIn("think_temperature", StrataEngine.sampling_keys(
            {"temperature": 0.6, "thinking_temperature": 0.9}, q4s=True))
        self.assertNotIn("think_temperature", StrataEngine.sampling_keys(
            {"temperature": 0.6, "thinking_temperature": 0.9}, ling32=True))

    def test_request_alias_and_config_defaults_are_normalized(self):
        req = {"think_temperature": 0.9}
        check_request_sampling(req)
        self.assertEqual(req["thinking_temperature"], 0.9)

        defaults = sampling_defaults_from_config(
            {"sampling": {"temperature": 0.6, "thinking_temperature": 0.9}})
        self.assertEqual(defaults["temperature"], 0.6)
        self.assertEqual(defaults["thinking_temperature"], 0.9)
        keys = StrataEngine.sampling_keys(defaults)
        self.assertIn("temperature=0.6", keys)
        self.assertIn("think_temperature=0.9", keys)


class Runconfig(unittest.TestCase):
    def test_view_value_and_validation(self):
        cfg = {"sampling": {"temperature": 0.6, "thinking_temperature": 0.9}}
        v = runconfig.view(cfg, "strata-qwen4.json")
        fields = {item["key"]: item for item in v["keys"]}
        self.assertEqual(fields["sampling.thinking_temperature"]["value"], 0.9)
        self.assertEqual(fields["sampling.thinking_temperature"]["kind"], "number")
        self.assertEqual(runconfig.value_of(cfg, "sampling.thinking_temperature"), 0.9)

        updated, changed = runconfig.apply(cfg, {"sampling.thinking_temperature": 1.1})
        self.assertEqual(changed, ["sampling.thinking_temperature"])
        self.assertEqual(updated["sampling"]["thinking_temperature"], 1.1)
        updated, changed = runconfig.apply(updated, {"sampling.thinking_temperature": 0})
        self.assertEqual(changed, ["sampling.thinking_temperature"])
        self.assertEqual(updated["sampling"]["thinking_temperature"], 0.0)

    def test_rejects_negative_non_numeric_and_non_finite(self):
        for value in (-0.1, True, "0.9", math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                runconfig.apply({}, {"sampling.thinking_temperature": value})
        with self.assertRaises(SystemExit):
            sampling_defaults_from_config({"sampling": {"thinking_temperature": -0.1}})


if __name__ == "__main__":
    unittest.main()
