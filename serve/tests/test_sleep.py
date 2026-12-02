"""Idle sleep: the engine sleeps between requests (its VRAM released, its process kept) and the next request wakes it."""
import json
import queue
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine.errors import EngineDied, WakeBlocked
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.server import start_asleep_words
from serve.service import Service
from serve.util.text import ByteTokenizer


class SleepyEngine(ProcessEngine):
    takes_text = False      # its generate() is the mock engine's: ids only

    def __init__(self, tok):
        self.reply = MockEngine(tok, "Hello.", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.asleep, self.unloaded, self.progress, self.restore_s = False, False, None, 0.0
        self.sleeps, self.wakes, self.closes = 0, 0, 0
        self.parked = None

    def alive(self):
        return True

    def can_sleep(self):
        return True

    def sleep(self, ram_check=None, ram_short=None, timeout=120.0):
        why = ram_check() if ram_check is not None else None
        if why is not None:
            raise ValueError(why)
        self.asleep = True
        self.sleeps += 1
        return {}

    def wake(self, timeout=120.0, vram_check=None):
        why = vram_check(self.parked) if vram_check is not None else None
        if why is not None:
            raise WakeBlocked(why)
        self.asleep = False
        self.wakes += 1
        return {}

    def unload(self):
        self.closes += 1
        self.unloaded = True

    def generate(self, *args, **kwargs):
        if self.asleep:
            raise AssertionError("a request reached a sleeping engine")
        yield from self.reply.generate(*args, **kwargs)


class IdleSleep(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = SleepyEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat(self):
        body = {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())

    def test_sleeps_when_idle_and_the_next_request_wakes_it(self):
        self.assertIn(self.chat()["choices"][0]["finish_reason"], ("stop", "length"))
        self.assertEqual(self.svc.sleep(idle_for=3600), "busy")          # a request just now: not idle yet
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None):
            self.assertEqual(self.svc.sleep(), "asleep")
            self.assertEqual(self.svc.sleep(), "asleep")                 # once
        self.assertEqual((self.engine.sleeps, self.engine.wakes), (1, 0))
        self.assertTrue(self.svc.v1_status()["asleep"])
        self.assertEqual(self.svc.metrics()["live"]["state"], "asleep")
        self.assertIn(self.chat()["choices"][0]["finish_reason"], ("stop", "length"))
        self.assertEqual((self.engine.sleeps, self.engine.wakes), (1, 1))
        self.assertFalse(self.engine.asleep)

    def test_stays_awake_when_the_gpu_state_would_not_fit_in_ram(self):
        with mock.patch.object(self.svc, "used_vram_mib", return_value=40000), \
                mock.patch("serve.service.available_ram_mib", return_value=44000):
            self.assertEqual(self.svc.sleep(), "no ram")
        self.assertEqual(self.engine.sleeps, 0)
        self.assertFalse(self.engine.asleep)

    def test_a_wake_into_a_card_someone_else_filled_names_the_holder_and_leaves_it_asleep(self):
        self.engine.parked = {0: 30000}
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None):
            self.assertEqual(self.svc.sleep(), "asleep")
        self.svc.WAKE_VRAM_WAIT_S = 0.0
        with mock.patch("serve.service.vram.free_mib", return_value=1000), \
                mock.patch("serve.service.vram.holders", return_value="pid 7 (some-program) 25.0 GiB on GPU 0"):
            body = {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(req, timeout=10)
            text = caught.exception.read().decode()
        self.assertEqual(caught.exception.code, 503)
        self.assertIn("pid 7 (some-program)", text)
        self.assertIn("GPU 0 needs 30000 MiB and has 1000 MiB free", text)
        self.assertEqual(self.engine.wakes, 0)                           # nothing was restored into a full card
        self.assertTrue(self.engine.asleep)                              # and it wakes once the memory is free
        with mock.patch("serve.service.vram.free_mib", return_value=40000):
            self.assertIn(self.chat()["choices"][0]["finish_reason"], ("stop", "length"))
        self.assertEqual(self.engine.wakes, 1)

    def test_the_wake_check_is_per_card(self):
        self.svc.WAKE_VRAM_WAIT_S = 0.0
        free = {0: 1000, 1: 60000}                                       # a idle second card must not hide a full main one
        with mock.patch("serve.service.vram.free_mib", side_effect=lambda g: free[g]), \
                mock.patch("serve.service.vram.holders", return_value="pid 9 (x) 28.0 GiB on GPU 0"):
            why = self.svc._wake_vram_check({0: 30000, 1: 5000})
            self.assertIn("GPU 0 needs 30000 MiB and has 1000 MiB free", why)
            self.assertNotIn("GPU 1", why)
            free[0] = 31000
            self.assertIsNone(self.svc._wake_vram_check({0: 30000, 1: 5000}))
            self.assertIsNone(self.svc._wake_vram_check(None))           # nothing known: nothing refused

    def test_an_unlisted_engine_falls_back_to_the_cards_used_memory(self):
        self.engine.proc = SimpleNamespace(pid=4242)
        with mock.patch("serve.service.vram.process_mib", return_value=None), \
                mock.patch.object(self.svc, "used_vram_mib", return_value=40000), \
                mock.patch("serve.service.available_ram_mib", return_value=44000):
            self.assertEqual(self.svc.sleep(), "no ram")                 # NVML cannot see the pid: not taken for 0 MiB
        self.assertEqual(self.engine.sleeps, 0)

    def test_the_ram_check_counts_the_engines_own_memory(self):
        self.engine.proc = SimpleNamespace(pid=4242)
        with mock.patch("serve.service.vram.process_mib", return_value=20000) as own, \
                mock.patch.object(self.svc, "used_vram_mib", return_value=90000), \
                mock.patch("serve.service.available_ram_mib", return_value=30000):
            self.assertEqual(self.svc.sleep(), "asleep")                 # another program's 70000 MiB are not the engine's
        own.assert_called_with(4242)

    def test_unload_does_not_wake_it(self):
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None):
            self.assertEqual(self.svc.sleep(), "asleep")
        self.svc.WAKE_VRAM_WAIT_S = 0.0
        with mock.patch("serve.service.vram.free_mib", return_value=1000):   # a card that could not take a wake
            self.assertEqual(self.svc.unload(), "unloaded")
        self.assertEqual((self.engine.wakes, self.engine.closes), (0, 1))   # close() resumes or kills it itself

    def test_no_sleep_once_the_server_is_stopping(self):
        self.svc.stop()
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None):
            self.assertEqual(self.svc.sleep(), "busy")
        self.assertEqual(self.engine.sleeps, 0)

    def test_start_asleep_sleeps_the_start_up_load_once(self):
        self.engine.spawn = ("basalt", ["--model", "m.basalt", "--start-asleep", "--sleep-free-ram-mib", "8192", "--serve"],
                             None, None, None)
        self.svc.start_asleep = True
        shown = []
        real_sleep = self.svc.sleep
        def sleep_seen(*a, **k):
            shown.append(self.svc.loading)                               # what the page shows while it goes to sleep
            return real_sleep(*a, **k)
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None), mock.patch.object(self.svc, "load"), \
                mock.patch.object(self.svc, "sleep", side_effect=sleep_seen):
            self.svc.start_load()
            for _ in range(200):                                         # the load runs on its own thread
                if self.engine.sleeps:
                    break
                threading.Event().wait(0.01)
        self.assertEqual(self.engine.sleeps, 1)
        self.assertTrue(self.engine.asleep)
        self.assertEqual(shown, [True])                                  # loading until asleep, never idle between
        for _ in range(200):
            if not self.svc.loading:
                break
            threading.Event().wait(0.01)
        self.assertFalse(self.svc.loading)
        self.assertEqual(self.engine.spawn[1], ["--model", "m.basalt", "--serve"])   # a later load fills its tiers as always
        self.assertIn(self.chat()["choices"][0]["finish_reason"], ("stop", "length"))
        self.assertEqual(self.engine.wakes, 1)                           # the first request wakes it

    def test_start_asleep_left_awake_by_a_request_says_so(self):
        self.engine.spawn = ("basalt", ["--start-asleep"], None, None, None)
        with mock.patch.object(self.svc, "sleep", return_value="busy"), mock.patch("builtins.print") as said:
            self.svc._boot_sleep()
        self.assertIn("did not start asleep (busy)", said.call_args[0][0])
        self.assertEqual(self.engine.spawn[1], [])

    def test_start_asleep_whose_engine_dies_leaves_the_next_request_to_start_it(self):
        self.engine.spawn = ("basalt", ["--start-asleep"], None, None, None)
        with mock.patch.object(self.svc, "sleep", side_effect=EngineDied("the engine ended")), \
                mock.patch("builtins.print") as said:
            self.svc._boot_sleep()                                       # no exception out of the boot thread
        self.assertIn("the start-up sleep failed (the engine ended)", said.call_args[0][0])
        self.assertIsNone(self.svc.boot_error)
        self.assertEqual(self.engine.spawn[1], [])                       # the restart loads awake

    def test_no_boot_sleep_without_the_option(self):
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None), mock.patch.object(self.svc, "load"), \
                mock.patch.object(self.svc, "_boot_sleep") as boot:
            self.svc.start_load()
            threading.Event().wait(0.2)
        boot.assert_not_called()

    def test_unsupported_without_the_driver(self):
        with mock.patch.object(self.engine, "can_sleep", return_value=False):
            self.assertEqual(self.svc.sleep(), "unsupported")


class StartAsleepWords(unittest.TestCase):
    """What the server passes the engine for start-asleep, and when it loads awake instead."""

    def test_on(self):
        known = {"--start-asleep", "--sleep-free-ram-mib"}
        self.assertEqual(start_asleep_words(None, True, True, known),
                         (["--start-asleep", "--sleep-free-ram-mib", str(Service.SLEEP_FREE_RAM_MIB)], None))
        self.assertEqual(start_asleep_words(16384, True, True, known)[0][-1], "16384")

    def test_an_engine_without_the_room_flag_gets_only_the_start_flag(self):
        self.assertEqual(start_asleep_words(None, True, True, {"--start-asleep"}), (["--start-asleep"], None))

    def test_off(self):
        for first, can_suspend, known, why in ((False, True, None, "only the first model loads at start"),
                                               (True, False, None, "cannot suspend"),
                                               (True, True, {"--serve"}, "no --start-asleep")):
            with self.subTest(why=why):
                words, said = start_asleep_words(None, first, can_suspend, known)
                self.assertEqual(words, [])
                self.assertIn(why, said)


class ScriptedEngine:
    """The engine's side of SLEEP, SLEEP_RAM and WAKE, with the machine's free RAM: a RAM copy of `copy_mib` that
    gives back what is asked (as far as it holds) and takes it again at the wake, or answers ERR when it has none."""

    def __init__(self, engine, avail_mib, copy_mib):
        self.engine, self.avail, self.copy = engine, avail_mib, copy_mib
        self.given, self.sent = 0, []
        self.wake_err = None            # the WAKE's ERR text, when the copy cannot come back

    def write(self, text):
        line = text.strip()
        self.sent.append(line)
        if line == "WAKE" and self.wake_err is not None:
            self.engine.lines.put(f"ERR WAKE: {self.wake_err}")
            return
        if line == "SLEEP" or line == "WAKE":
            if line == "WAKE":
                self.avail -= self.given
                self.given = 0
            self.engine.lines.put("VRAM reserve_mib=1024 expert_slots=128")
        elif line.startswith("SLEEP_RAM "):
            if self.copy is None:
                self.engine.lines.put("ERR SLEEP_RAM: no RAM copy")
                return
            give = min(int(line.split()[1]) >> 20, self.copy - self.given)
            self.given += give
            self.avail += give
            self.engine.lines.put(f"SLEEP_RAM given_mib={give}")


class SleepGivesRamBack(unittest.TestCase):
    """A sleep whose GPU state does not fit has the RAM copy of the experts make the room (SLEEP_RAM); the wake reads it
    back. The real ProcessEngine protocol against a scripted engine."""
    GPU_STATE_MIB = 6000

    def make(self, avail_mib, copy_mib):
        tok = ByteTokenizer()
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ended = False
        e.info = {"sleep_ram": 1}                                       # it has a RAM copy to give back
        e.lines = queue.Queue()
        e.wlock = threading.Lock()
        script = ScriptedEngine(e, avail_mib, copy_mib)
        e.proc = SimpleNamespace(pid=4242, poll=lambda: None, kill=lambda: None, wait=lambda timeout=None: 0,
                                 stdin=SimpleNamespace(write=script.write, flush=lambda: None))
        svc = Service(e, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        patches = [mock.patch("serve.service.available_ram_mib", side_effect=lambda: script.avail),
                   mock.patch("serve.service.vram.process_mib", return_value=self.GPU_STATE_MIB),
                   mock.patch("serve.engine.process.vram.process_by_gpu", return_value={0: self.GPU_STATE_MIB}),
                   mock.patch("serve.engine.process.suspend.available", return_value=True),
                   mock.patch("serve.engine.process.suspend.suspend", return_value=None),
                   mock.patch("serve.engine.process.suspend.resume", return_value=None)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return svc, e, script

    def test_the_ram_copy_makes_the_room_and_the_wake_takes_it_back(self):
        svc, e, script = self.make(avail_mib=8000, copy_mib=60000)      # 6000 of GPU state, 8192 to keep: 6192 short
        with mock.patch("builtins.print") as said:
            self.assertEqual(svc.sleep(), "asleep")
        self.assertEqual(script.sent, ["SLEEP", f"SLEEP_RAM {(6192 + svc.SLEEP_RAM_SLACK_MIB) << 20}"])
        self.assertTrue(e.asleep)
        self.assertEqual(e.ram_given_mib, 6192 + svc.SLEEP_RAM_SLACK_MIB)
        self.assertIn(f"{e.ram_given_mib} MiB of its RAM copy of the experts given back", said.call_args[0][0])
        svc._wake()
        self.assertEqual(script.sent[-1], "WAKE")
        self.assertEqual((e.asleep, e.ram_given_mib, script.given), (False, 0, 0))

    def test_no_room_to_make_when_the_state_fits(self):
        svc, e, script = self.make(avail_mib=40000, copy_mib=60000)
        self.assertEqual(svc.sleep(), "asleep")
        self.assertEqual(script.sent, ["SLEEP"])
        self.assertEqual(e.ram_given_mib, 0)

    def test_the_setting_moves_the_room_kept(self):
        svc, e, script = self.make(avail_mib=40000, copy_mib=60000)
        svc.sleep_free_ram_mib = 50000                                  # 40000 - 6000 leaves 34000: 16000 short
        self.assertEqual(svc.sleep(), "asleep")
        self.assertEqual(script.sent, ["SLEEP", f"SLEEP_RAM {(16000 + svc.SLEEP_RAM_SLACK_MIB) << 20}"])

    def test_a_copy_too_small_leaves_it_awake_and_restored(self):
        svc, e, script = self.make(avail_mib=8000, copy_mib=1000)
        with mock.patch("builtins.print") as said:
            self.assertEqual(svc.sleep(), "no ram")
        self.assertEqual(script.sent[0], "SLEEP")
        self.assertTrue(script.sent[1].startswith("SLEEP_RAM "))
        self.assertEqual(script.sent[2], "WAKE")                         # the wake reads back what was given
        self.assertEqual((e.asleep, e.ram_given_mib, script.given, script.avail), (False, 0, 0, 8000))
        self.assertIn("after 1000 MiB of the RAM copy of the experts was given back", said.call_args[0][0])

    def test_a_failed_wake_after_a_refused_sleep_ends_the_engine(self):
        svc, e, script = self.make(avail_mib=8000, copy_mib=1000)
        script.wake_err = "the driver refused to register the RAM copy again"
        with self.assertRaises(EngineDied):
            svc.sleep()
        self.assertEqual(script.sent[-1], "WAKE")
        self.assertTrue(e.ended)                                        # the next request starts it again
        self.assertEqual((e.asleep, e.ram_given_mib), (False, 0))

    def test_a_model_with_no_copy_to_give_stays_awake(self):
        svc, e, script = self.make(avail_mib=8000, copy_mib=None)
        with mock.patch("builtins.print") as said:
            self.assertEqual(svc.sleep(), "no ram")
        self.assertEqual(script.sent[0::2], ["SLEEP", "WAKE"])
        self.assertIn("gave nothing back", said.call_args[0][0])
        self.assertFalse(e.asleep)

    def test_an_engine_with_no_copy_to_give_is_not_asked(self):
        svc, e, script = self.make(avail_mib=8000, copy_mib=60000)
        e.info = {}                                                     # no sleep_ram=1 on its INFO line
        with mock.patch("builtins.print") as said:
            self.assertEqual(svc.sleep(), "no ram")
        self.assertEqual(script.sent, ["SLEEP", "WAKE"])
        self.assertNotIn("asking the RAM copy", " ".join(str(c.args[0]) for c in said.call_args_list))

    def test_a_check_without_a_shortfall_keeps_the_copy(self):
        svc, e, script = self.make(avail_mib=8000, copy_mib=60000)
        self.assertEqual(svc.sleep(fits=svc._sleep_fits), "no ram")    # a check alone: nothing asked of the copy
        self.assertEqual(script.sent, ["SLEEP", "WAKE"])

    def test_a_park_makes_its_room_from_the_copy(self):
        svc, e, script = self.make(avail_mib=8000, copy_mib=60000)
        with mock.patch("builtins.print"):
            self.assertEqual(svc.park(svc._sleep_fits, lambda: svc._sleep_ram_short(3072, 100000)), "asleep")
        self.assertEqual(script.sent, ["SLEEP", f"SLEEP_RAM {(6192 + svc.SLEEP_RAM_SLACK_MIB) << 20}"])

    def test_a_park_keeps_the_larger_of_the_floor_and_the_setting_and_fits_the_budget(self):
        svc, e, script = self.make(avail_mib=40000, copy_mib=60000)
        with mock.patch("builtins.print") as said:
            self.assertEqual(svc._sleep_ram_short(50000, 100000), 16000 + svc.SLEEP_RAM_SLACK_MIB)   # the floor
            with mock.patch.object(svc, "park_need_mib", return_value=30000):
                self.assertEqual(svc._sleep_ram_short(3072, 20000), 10000 + svc.SLEEP_RAM_SLACK_MIB)  # the budget
        self.assertIn("30000 MiB held of a 20000 MiB budget", said.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
