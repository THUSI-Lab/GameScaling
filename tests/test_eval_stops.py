"""Offline stop-setting regressions: python tests/test_eval_stops.py.

Execute the real GameWorld request builder without importing the browser/game
runtime. Only image encoding and the unrelated reasoning prefill are stubbed.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
GAMEWORLD = ROOT / "evaluation/bench_eval/gameworld/agents/mm_agents/qwen_3_vl_sft.py"
OPENHA = ROOT / "evaluation/openha_minecraft/run_eval_qwen3vl_online.sh"


def gameworld_request(env):
    tree = ast.parse(GAMEWORLD.read_text())
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in {"_ACTION_END", "_ACTION_END_TOKEN_ID"}
            for t in node.targets
        ):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "_stop_config":
            nodes.append(node)
        elif isinstance(node, ast.ClassDef):
            nodes.extend(n for n in node.body if isinstance(n, ast.FunctionDef)
                         and n.name == "build_request_payload")
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    namespace = {"os": os, "_think_prefill": lambda: None}
    with patch.dict(os.environ, env, clear=True):
        exec(compile(module, str(GAMEWORLD), "exec"), namespace)
        agent = SimpleNamespace(
            _model="gamescaling", config=SimpleNamespace(temperature=1.0, max_tokens=1024),
            _build_data_url=lambda path: "data:image/png;base64,offline",
        )
        return namespace["build_request_payload"](
            agent, system_prompt="test", user_prompt="current game screen",
            memory_entries=[], screenshot_path=Path("offline.png"),
            screen_width=640, screen_height=480,
        )


def openha_stop_body(env):
    source = OPENHA.read_text()
    start = source.rindex("STOP_MODE=${STOP_MODE:-")
    end = source.index("\nesac", start) + len("\nesac")
    script = source[start:end] + '\nprintf "%s" "$EXTRA_BODY_JSON"\n'
    return json.loads(subprocess.check_output(["/bin/bash", "-c", script], env=env, text=True))


class StopSettingsTest(unittest.TestCase):
    def test_gameworld_default_uses_string_without_any_token_id(self):
        body = gameworld_request({})
        self.assertEqual(body["stop"], ["<|action_end|>"])
        self.assertNotIn("stop_token_ids", body)
        self.assertTrue(body["include_stop_str_in_output"])

    def test_gameworld_explicit_token_ids_remain_supported(self):
        body = gameworld_request({"SFT_STOP_TOKEN_IDS": "151670, 151645"})
        self.assertEqual(body["stop_token_ids"], [151670, 151645])
        self.assertNotIn("stop", body)

    def test_gameworld_legacy_action_end_id_is_opt_in(self):
        body = gameworld_request({"SFT_ACTION_END_TOKEN_ID": "151670"})
        self.assertEqual(body["stop"], ["<|action_end|>"])
        self.assertEqual(body["stop_token_ids"], [151670])

    def test_gameworld_string_override_replaces_legacy_id(self):
        body = gameworld_request({"SFT_ACTION_END_TOKEN_ID": "151670", "SFT_STOP": "<|action_end|>"})
        self.assertEqual(body["stop"], ["<|action_end|>"])
        self.assertNotIn("stop_token_ids", body)

    def test_openha_default_uses_string_without_any_token_id(self):
        self.assertEqual(openha_stop_body({}), {
            "stop": ["<|action_end|>"], "include_stop_str_in_output": True,
        })

    def test_openha_explicit_legacy_token_mode_remains_supported(self):
        self.assertEqual(openha_stop_body({"STOP_MODE": "token"}), {
            "stop_token_ids": [151670], "include_stop_str_in_output": True,
        })


if __name__ == "__main__":
    unittest.main()
