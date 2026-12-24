import asyncio
import json
import tempfile
import unittest
from types import SimpleNamespace
from long_horizon_rl.cancellation import cancel_aware_client
from long_horizon_rl.group_selection import CancellationLedger, select_attempts


class Client:
    def __init__(self):
        self.started = asyncio.Queue()
        self.aborts = []
        self.releases = []
        self.events = {}

        async def abort(request_id, reset_prefix_cache):
            self.aborts.append((request_id, reset_prefix_cache))
            return {"aborted": True}

        self.server = SimpleNamespace(abort_request=SimpleNamespace(remote=abort))

    async def _acquire_server(self, request_id, **kwargs):
        return "server", self.server

    def _vllm_request_id(self, request_id):
        return request_id + "/actual"

    async def generate(self, request_id):
        await self._acquire_server(request_id)
        actual = self._vllm_request_id(request_id)
        try:
            event = self.events.setdefault(request_id, asyncio.Event())
            await self.started.put(actual)
            await event.wait()
            return actual
        finally:
            self.releases.append(request_id)


class CancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_early_abort_failures_block_group_without_cleanup_receipt(self):
        for fault in ("refused", "exception", "timeout"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                original = Client()
                released = asyncio.Event()
                loser_done = asyncio.Event()
                receipts = []

                async def abort(request_id, reset_prefix_cache):
                    if fault == "exception":
                        raise OSError("RPC unavailable")
                    if fault == "timeout":
                        await released.wait()
                    return {"aborted": False, "error": "abort refused"}

                original.server.abort_request.remote = abort
                wrapped = cancel_aware_client(
                    original, timeout=0.01, on_abort=receipts.append
                )
                ledger = CancellationLedger(directory)

                async def factory(uid):
                    if uid == "good":
                        await loser_done.wait()
                        await asyncio.sleep(0.01)
                        return uid
                    task = asyncio.create_task(wrapped.generate(uid))
                    await original.started.get()
                    task.cancel()
                    try:
                        return await task
                    finally:
                        loser_done.set()

                try:
                    with self.assertRaisesRegex(RuntimeError, "cancellation failed"):
                        await select_attempts(factory, ["good", "bad"], 1, bool, ledger)
                    self.assertFalse(receipts)
                    saved = json.loads(ledger.path("bad").read_text())
                    self.assertNotIn("cleanup_acknowledgement", saved)
                finally:
                    released.set()

    async def test_already_finished_request_acknowledges_cancellation(self):
        original = Client()
        receipts = []

        async def abort(request_id, reset_prefix_cache):
            return {"aborted": False, "error": f"Request {request_id} not found"}

        original.server.abort_request.remote = abort
        wrapped = cancel_aware_client(original, on_abort=receipts.append)
        task = asyncio.create_task(wrapped.generate("finished"))
        await original.started.get()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(len(receipts), 1)

    async def test_cancel_one_concurrent_request(self):
        original = Client()
        receipts = []
        wrapped = cancel_aware_client(original, on_abort=receipts.append)
        first = asyncio.create_task(wrapped.generate("first"))
        second = asyncio.create_task(wrapped.generate("second"))
        await original.started.get()
        await original.started.get()
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual(original.aborts, [("first/actual", False)])
        self.assertEqual(
            receipts,
            [{"request_id": "first/actual", "acknowledgement": {"aborted": True}}],
        )
        original.events["second"].set()
        self.assertEqual(await second, "second/actual")
        self.assertCountEqual(original.releases, ["first", "second"])
        self.assertIs(cancel_aware_client(wrapped), wrapped)

    async def test_normal_completion_does_not_abort(self):
        original = Client()
        wrapped = cancel_aware_client(original)
        task = asyncio.create_task(wrapped.generate("normal"))
        await original.started.get()
        original.events["normal"].set()
        await task
        self.assertEqual(original.aborts, [])
