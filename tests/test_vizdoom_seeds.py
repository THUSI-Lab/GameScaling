"""Offline seed regressions: python tests/test_vizdoom_seeds.py.

Import the actual runner with lightweight game-engine/model stubs. These tests
exercise its seed selection, reset calls and result logging without a GPU or
ViZDoom installation; they do not simulate gameplay or model sampling.
"""

from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ARENA = ROOT / "evaluation/bench_eval/vizdoom/vizdoom_arena"
# Fixed protocol vectors guard against silently changing the evaluation suite.
FIRST_SEEDS = {
    "battle1": 20261052,
    "battle2": 20260870,
    "defend_the_center": 20261730,
    "defend_the_line": 20261265,
}


class StubAgent:
    n_unparsed = n_errors = 0

    def __init__(self, **kwargs):
        self.seed = kwargs.get("seed")

    def health_check(self):
        return True

    def warmup(self):
        return 0


class StubEnv:
    done = True
    tics_elapsed = fastforward_tics = held_tics = 0
    reset_seeds = []

    def __init__(self, *args, **kwargs):
        pass

    def reset(self, seed=None):
        self.reset_seeds.append(seed)

    def episode_score(self):
        return 0

    def game_variables(self):
        return {}

    def close(self):
        pass


def load_runner():
    package = "_vizdoom_seed_test"
    modules = {}
    for name, attrs in {
        package: {"__path__": [str(ARENA)]},
        f"{package}.action": {"CHUNK_STEPS": 6, "ActionChunk": object,
                              "parse_chunk": None, "split_reasoning": None},
        f"{package}.agent": {"DoomPolicyAgent": StubAgent, "RandomAgent": StubAgent},
        f"{package}.env": {"DEFAULT_RESOLUTION": (1280, 720), "VizDoomEnv": StubEnv},
        f"{package}.prompts": {"build_system_prompt": lambda *args, **kwargs: "test"},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        modules[name] = module
    with patch.dict(sys.modules, modules):
        # games.py is dependency-free: use the real map catalog and settings.
        spec = importlib.util.spec_from_file_location(f"{package}.runner", ARENA / "runner.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        return runner


def seed_suite(runner):
    return {game: [runner.episode_seed(game, ep) for ep in range(10)]
            for game in FIRST_SEEDS}


class VizDoomSeedsTest(unittest.TestCase):
    def test_fixed_suite_vectors(self):
        runner = load_runner()
        self.assertEqual(set(runner.get_game.__globals__["SUITE"]), set(FIRST_SEEDS))
        for game, first in FIRST_SEEDS.items():
            self.assertEqual(
                [runner.episode_seed(game, ep) for ep in range(10)],
                [first + ep * 7919 for ep in range(10)],
            )

    def test_suite_is_identical_across_process_hash_seeds(self):
        expected = seed_suite(load_runner())
        for salt in (None, None, "random", "random", "0", "1", "8675309"):
            with self.subTest(PYTHONHASHSEED=salt):
                env = dict(os.environ)
                env.pop("PYTHONHASHSEED", None)
                if salt is not None:
                    env["PYTHONHASHSEED"] = salt
                actual = subprocess.check_output(
                    [sys.executable, str(Path(__file__).resolve()), "--emit-seeds"],
                    env=env, text=True,
                )
                self.assertEqual(json.loads(actual), expected)

    def test_default_seed_reaches_environment_and_log_for_all_models_and_clocks(self):
        runner = load_runner()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            for model in ("checkpoint-a", "checkpoint-b"):
                for clock in ("pdq", "lcrt", "rt", "trt"):
                    for game, first in FIRST_SEEDS.items():
                        with self.subTest(model=model, clock=clock, game=game):
                            out = Path(tmp) / model / clock
                            result = runner.run_episode(
                                game, 2, served_name=model, output_root=str(out),
                                clock_mode=clock,
                            )
                            expected = first + 2 * 7919
                            self.assertEqual(StubEnv.reset_seeds[-1], expected)
                            self.assertEqual(result["seed"], expected)
                            record = next((out / game).glob("*/result.json"))
                            self.assertEqual(json.loads(record.read_text())["seed"], expected)

    def test_explicit_seed_override_including_zero_is_preserved(self):
        runner = load_runner()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            for seed in (0, 123456):
                out = Path(tmp) / str(seed)
                result = runner.run_episode(
                    "battle1", 7, served_name="custom-seed", output_root=str(out),
                    agent_kind="random", seed=seed,
                )
                self.assertEqual(StubEnv.reset_seeds[-1], seed)
                self.assertEqual(result["seed"], seed)
                record = next(out.glob("battle1/*/result.json"))
                self.assertEqual(json.loads(record.read_text())["seed"], seed)


if __name__ == "__main__":
    if sys.argv[1:] == ["--emit-seeds"]:
        print(json.dumps(seed_suite(load_runner()), sort_keys=True))
    else:
        unittest.main()
