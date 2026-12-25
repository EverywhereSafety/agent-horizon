"""Exercise the framed grading RPC with a trusted deterministic subprocess."""

import asyncio
import json
import shutil
import sys
from pathlib import Path

import pytest

from examples.smoke import FixtureTokenizer
from long_horizon_rl.continuation import ContinuationStore
from long_horizon_rl.contracts import Config, Generation
from long_horizon_rl.diagnostics.provenance_check import check_segments, read_audit_rows
from long_horizon_rl.episode import run_episode
from long_horizon_rl.sandbox import (
    IsolatedEnvironment,
    SandboxInvalidTimeoutScore,
    SandboxTimeoutScoreUnavailable,
)


class TrustedTestWorker(IsolatedEnvironment):
    instances = []

    def __init__(self, record, timeout=5):
        super().__init__(record, timeout=timeout)
        self.instances.append(self)

    def command(self):
        worker = (
            Path(__file__).resolve().parents[1] / "long_horizon_rl/sandbox_worker.py"
        )
        if sys.platform == "darwin":
            # macOS rejects the Linux address-space limit. This child only
            # runs the trusted test counter.
            shim = """
import resource, runpy, sys
set_limit = resource.setrlimit
def setrlimit(kind, limits):
    if kind != resource.RLIMIT_AS:
        set_limit(kind, limits)
resource.setrlimit = setrlimit
runpy.run_path(sys.argv.pop(1), run_name="__main__")
"""
            return [
                sys.executable,
                "-I",
                "-c",
                shim,
                str(worker),
                str(self.frame_limit),
            ]
        return [sys.executable, "-I", str(worker), str(self.frame_limit)]


def test_score_rpc_uses_fresh_restored_state_and_reaps_the_grader():
    async def exercise():
        record = {
            "initial_state_variable": 0,
            "latent_dynamics": """
class LatentDynamics: pass
class Env:
    def __init__(self, dynamics, start):
        self.value = start
    def score_timeout(self):
        return self.value / 10
""",
            "tool_implementations": [
                "def advance():\n    env.value+=1\n    return {'done':False}"
            ],
            "tool_schemas": [{"name": "advance"}],
        }
        TrustedTestWorker.instances.clear()
        env = await TrustedTestWorker(record).start()
        try:
            zero = await env.snapshot()
            await env.step({"tool": "advance"})
            first = await env.snapshot()
            await env.step({"tool": "advance"})
        finally:
            await env.close()
        assert await env.score_committed_timeout(zero) == 0.0
        assert await env.score_committed_timeout(first) == 0.1
        graders = TrustedTestWorker.instances[1:]
        assert len(graders) == 2 and all(grader.process is None for grader in graders)
        env.record["latent_dynamics"] = record["latent_dynamics"].replace(
            "return self.value / 10", "return float('inf')"
        )
        with pytest.raises(SandboxInvalidTimeoutScore, match="nonfinite_reward"):
            await env.score_committed_timeout(first)
        env.record["latent_dynamics"] = record["latent_dynamics"].split(
            "    def score_timeout"
        )[0]
        with pytest.raises(SandboxTimeoutScoreUnavailable):
            await env.score_committed_timeout(first)
        assert all(worker.process is None for worker in TrustedTestWorker.instances)

    asyncio.run(exercise())


@pytest.mark.skipif(not shutil.which("bwrap"), reason="bubblewrap unavailable")
@pytest.mark.parametrize("score", [0.0, 0.25])
def test_wall_clock_deadline_grades_the_committed_bubblewrap_state(tmp_path, score):
    class Sandbox(IsolatedEnvironment):
        processes = []

        async def start(self):
            await super().start()
            self.processes.append(self.process)
            return self

    class Backend:
        async def generate(self, ids, cap, version, uid, turn):
            return Generation(
                [20 + turn], [-0.25], '{"tool":"advance"}', version + turn
            )

    record = {
        "prompt_uid": "sandbox-counter",
        "messages": [],
        "initial_state_variable": score,
        "latent_dynamics": """
import time
class LatentDynamics: pass
class Env:
    def __init__(self, dynamics, score):
        self.count = 0
        self.score = score
    def score_timeout(self):
        return self.score + (self.count - 2) / 8
""",
        "tool_implementations": [
            """
def advance():
    env.count += 1
    if env.count == 4:
        time.sleep(30)
    return {"done": False, "count": env.count}
"""
        ],
        "tool_schemas": [{"name": "advance"}],
    }
    config = Config(episode_timeout_seconds=1.0, timeout_scoring_seconds=2.0)
    store = ContinuationStore(tmp_path / "continuation.json", record, config)
    audit = tmp_path / "rollout.jsonl"

    async def exercise():
        env = await Sandbox(record).start()
        return await run_episode(
            record,
            "sandbox-counter/0",
            4,
            Backend(),
            FixtureTokenizer(),
            env,
            config,
            audit_path=audit,
            continuation=store,
            checkpoint_interval=2,
        )

    result = asyncio.run(exercise())
    assert len(Sandbox.processes) == 2
    assert all(process.returncode is not None for process in Sandbox.processes)
    assert result.termination == "episode_timeout" and result.reward == score
    assert result.timeout_assessment["reward_valid"] is True
    assert result.timeout_assessment["committed_next_turn"] == 2
    assert (result.min_served_version, result.max_served_version) == (4, 5)
    with audit.open() as handle:
        rows = read_audit_rows(
            handle, result.timeout_assessment["committed_audit_offset"]
        )
        assert check_segments(rows, result.segments)["policy_tokens"] == 2
        assert json.loads(handle.readline())["turn"] == 2
