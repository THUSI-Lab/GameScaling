"""Offline regressions for ViZDoom history_evict_chunk: python tests/test_vizdoom_history_evict.py.

Exercises chunked history eviction in DoomPolicyAgent, plumbing through
runner.run_episode and scripts/run_benchmark.py, and result.json logging
without a GPU, model server, or ViZDoom installation.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
VZD_ROOT = ROOT / "evaluation/bench_eval/vizdoom"
ARENA = VZD_ROOT / "vizdoom_arena"
BENCH_SCRIPT = VZD_ROOT / "scripts/run_benchmark.py"


class RecordingAgent:
    n_unparsed = n_errors = 0
    calls: list[dict] = []

    def __init__(self, **kwargs):
        RecordingAgent.calls.append(dict(kwargs))

    def health_check(self):
        return True

    def warmup(self):
        return 0


class StubEnv:
    done = True
    tics_elapsed = fastforward_tics = held_tics = 0

    def __init__(self, *args, **kwargs):
        pass

    def reset(self, seed=None):
        return None

    def episode_score(self):
        return 0.0

    def game_variables(self):
        return {}

    def close(self):
        pass


def load_runner():
    package = "_vizdoom_evict_runner_test"
    modules = {}
    for name, attrs in {
        package: {"__path__": [str(ARENA)]},
        f"{package}.action": {"CHUNK_STEPS": 6, "ActionChunk": object,
                              "parse_chunk": None, "split_reasoning": None},
        f"{package}.agent": {"DoomPolicyAgent": RecordingAgent, "RandomAgent": RecordingAgent},
        f"{package}.env": {"DEFAULT_RESOLUTION": (1280, 720), "VizDoomEnv": StubEnv},
        f"{package}.prompts": {"build_system_prompt": lambda *args, **kwargs: "test"},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        modules[name] = module
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location(f"{package}.runner", ARENA / "runner.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        return runner


def load_agent_module():
    package = "_vizdoom_evict_agent_test"
    modules = {}
    for name, attrs in {
        package: {"__path__": [str(ARENA)]},
        f"{package}.action": {
            "ACTION_END": "<|action_end|>",
            "ACTION_START": "<|action_start|>",
            "parse_chunk": lambda _text: None,
            "split_reasoning": lambda _text: ("", "", False),
        },
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        modules[name] = module
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location(f"{package}.agent", ARENA / "agent.py")
        agent_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(agent_mod)
        return agent_mod


def load_benchmark_script(run_episode_fn):
    modules = {
        "vizdoom_arena": ModuleType("vizdoom_arena"),
        "vizdoom_arena.games": ModuleType("vizdoom_arena.games"),
        "vizdoom_arena.objectives": ModuleType("vizdoom_arena.objectives"),
        "vizdoom_arena.prompts": ModuleType("vizdoom_arena.prompts"),
        "vizdoom_arena.runner": ModuleType("vizdoom_arena.runner"),
    }
    modules["vizdoom_arena"].__path__ = [str(ARENA)]
    modules["vizdoom_arena.games"].SUITE = ("battle1", "defend_the_center")
    modules["vizdoom_arena.games"].get_game = lambda name: name
    modules["vizdoom_arena.objectives"].DEFAULT_OBJECTIVES = ""
    modules["vizdoom_arena.objectives"].load_objectives = lambda *args, **kwargs: {}
    modules["vizdoom_arena.prompts"].OBJECTIVE_POSITIONS = ("rules", "end")
    modules["vizdoom_arena.runner"].run_episode = run_episode_fn

    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("_run_benchmark_evict_test", BENCH_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


class HistoryEvictTest(unittest.TestCase):
    def setUp(self):
        RecordingAgent.calls.clear()

    def test_trim_history_sliding_and_chunked(self):
        agent_mod = load_agent_module()
        Turn = agent_mod.Turn

        def simulate(history_len: int, evict_chunk: int, n_turns: int) -> list[int]:
            agent = agent_mod.DoomPolicyAgent(
                model="test",
                system_prompt="sys",
                history_len=history_len,
                history_evict_chunk=evict_chunk,
            )
            try:
                for i in range(n_turns):
                    agent._history.append(Turn(image=None, url=f"u{i}", reasoning="", action=f"a{i}"))
                    agent._trim_history()
                return [int(t.url[1:]) for t in agent._history]
            finally:
                agent.close()

        # Sliding window (evict=1): after 6 turns, drops only turn 0 -> [1, 2, 3, 4, 5]
        self.assertEqual(simulate(5, 1, 6), [1, 2, 3, 4, 5])
        # Chunked (evict=4): after 6 turns, drops 0..3 -> [4, 5]
        self.assertEqual(simulate(5, 4, 6), [4, 5])
        # Chunked (evict=5): after 6 turns, drops 0..4 -> [5], then grows to 5 before next evict
        self.assertEqual(simulate(5, 5, 6), [5])
        self.assertEqual(simulate(5, 5, 10), [5, 6, 7, 8, 9])
        self.assertEqual(simulate(5, 5, 11), [10])
        # Chunk larger than history_len empties cleanly without error
        self.assertEqual(simulate(3, 10, 4), [])

    def test_runner_defaults_and_forwards_history_evict_chunk(self):
        runner = load_runner()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            res_default = runner.run_episode(
                "defend_the_center", 0, served_name="m-default", output_root=tmp,
            )
            self.assertEqual(RecordingAgent.calls[-1]["history_evict_chunk"], 1)
            self.assertEqual(res_default["parameters"]["history_evict_chunk"], 1)

            res_chunk = runner.run_episode(
                "defend_the_center", 0, served_name="m-chunk", output_root=tmp,
                history_len=5, history_evict_chunk=5,
            )
            self.assertEqual(RecordingAgent.calls[-1]["history_evict_chunk"], 5)
            self.assertEqual(res_chunk["parameters"]["history_evict_chunk"], 5)
            record = next((Path(tmp) / "defend_the_center").glob("*__m-chunk__ep0/result.json"))
            self.assertEqual(json.loads(record.read_text())["parameters"]["history_evict_chunk"], 5)

    def test_runner_rejects_non_positive_history_evict_chunk(self):
        runner = load_runner()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            for bad in (0, -3):
                with self.assertRaises(ValueError):
                    runner.run_episode(
                        "battle1", 0, served_name="m-bad", output_root=tmp,
                        history_evict_chunk=bad,
                    )

    def test_cli_parses_history_evict_chunk_and_config_fallback(self):
        captured: list[dict] = []

        def fake_run_episode(game, ep, **kwargs):
            captured.append({"game": game, "ep": ep, **kwargs})
            return {}

        bench = load_benchmark_script(fake_run_episode)
        with tempfile.TemporaryDirectory() as tmp:
            # Uses config fallback when CLI flag is omitted (patched load_config
            # keeps this offline test independent of optional pyyaml).
            argv = [
                "run_benchmark.py", "--served-name", "cfg-test",
                "--units", "battle1:0", "--output-root", tmp,
            ]
            with patch.object(
                bench, "load_config",
                return_value={"agent": {"history_len": 5, "history_evict_chunk": 4}},
            ):
                with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                    rc = bench.main()
                self.assertEqual(rc, 0)
                self.assertEqual(captured[-1]["history_evict_chunk"], 4)

                # CLI flag overrides config value
                argv_override = argv + ["--history-evict-chunk", "5"]
                with patch.object(sys, "argv", argv_override), redirect_stdout(io.StringIO()):
                    rc = bench.main()
                self.assertEqual(rc, 0)
                self.assertEqual(captured[-1]["history_evict_chunk"], 5)

                # Non-positive CLI value is rejected cleanly
                argv_bad = argv + ["--history-evict-chunk", "0"]
                with patch.object(sys, "argv", argv_bad), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        bench.main()
                self.assertNotEqual(ctx.exception.code, 0)

            # Defaults to 1 when neither config nor CLI sets it
            with patch.object(bench, "load_config", return_value={}):
                with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                    rc = bench.main()
                self.assertEqual(rc, 0)
                self.assertEqual(captured[-1]["history_evict_chunk"], 1)


if __name__ == "__main__":
    unittest.main()
