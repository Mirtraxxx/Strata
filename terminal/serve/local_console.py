"""Local add-on: the live console (serve/console_view.py) on top of an UNMODIFIED serve/server.py.

Start it instead of server.py, with the same arguments:

    python -u serve/local_console.py --engine strata --config strata-swift-iq3_xxs-uncensored.json --port 8080 --open

server.py stays exactly as upstream ships it, so `git pull` never conflicts: this file and console_view.py are not
in the repository, and they change the server only from the outside, by wrapping a few of its functions at start-up.
If an update renames something a hook needs, that hook is skipped with a warning and the server still runs (with
its own plain progress lines for that part).

What it does (the same as the old in-place edits of server.py):
- one LlamaConsole per request, fed from the engine's protocol lines (PP, T, RESUME/REUSED, DONE, ERR);
- a "waiting" row for requests queued behind the running one (one at a time, without "parallel");
- with "parallel": N (the engine's batch slots) every request keeps its own row: the console in use is per HTTP
  thread, the slots' own BT/BDONE lines are tapped too, and the finish line is printed once when the request ends
  (a request moved between the solo path and a slot is STOPped and goes on: that DONE is not its end);
- the console letter of each client conversation (console_view.worker_for);
- server.py's own once-a-second progress lines and its "done:" line are silenced (the console shows both);
- server.py's VRAM-resize line is replaced by a timestamped one: a line whenever POST /v1/vram shrinks or grows the
  expert cache (how many GiB/experts now vs full, MiB free);
- a 120 s socket timeout per HTTP request, so a client that stops reading cannot hold the queue forever;
- cache heal: an engine started while the card was briefly full (e.g. the automatic restart after a hang, or ComfyUI
  holding VRAM) sizes `--expert-cache auto` too small and keeps that until the next start.  When Strata has been idle
  a while, its cache has not been resized on purpose (POST /v1/vram), ComfyUI is not rendering and the card has well
  over the engine's reserve free, the engine is started again once so it sizes the cache on the free card.
- ask the ComfyUI gate for the GPU back: after a render the gate leaves the expert cache shrunk (POST /v1/vram) until it
  notices Strata is needed, which for a client calling :8080 directly (the coding agents) takes a minute at the
  small cache's ~8x slower prompt reading.  When a generation request arrives while the cache is shrunk, it calls the
  gate's POST /gate/prepare first (one request does, the others wait for it; 30 s at most; a gate that is down or
  fails changes nothing).  This runs BEFORE the request takes any lock: the gate's grow-back is a POST /v1/vram, which
  takes the service's FIFO and the engine's control lock, so asking while holding either would deadlock.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from serve import console_view as cv  # noqa: E402  (panel mode takes over stdout at import)
from serve import server as srv  # noqa: E402
from serve.console_view import LlamaConsole  # noqa: E402

_REQ = threading.local()          # per HTTP handler thread: .worker (conversation letter), .console (task, worker, waiter)


def _warn(what: str, e: Exception) -> None:
    print(f"[console] hook '{what}' skipped ({type(e).__name__}: {e}); server.py changed - update serve/local_console.py",
          flush=True)


def spec_label(args: list[str]) -> str:
    """What speculative decoding the engine runs: DFlash2 or MTP draft layer, --spec tokens per window."""
    def val(flag):
        return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None
    spec, mtp, draft, minp = val("--spec"), val("--mtp"), val("--draft"), val("--spec-min-p")
    if draft == "dflash2":
        out = f"DFlash2, --spec {spec or 8}"
        conf = val("--draft-conf")
        return out + (f", --draft-conf {conf}" if conf else "")
    if not spec or not mtp:
        return "none"
    out = f"MTP draft layer, --spec {spec} (up to {max(0, int(spec) - 1)} drafts per verify round)"
    return out + (f", --spec-min-p {minp}" if minp else "")


class _TapQueue:
    """Wraps StrataEngine.lines (and each batch slot's queue): every line a request's thread reads also goes to that
    request's console (_REQ.con: with "parallel" several requests read at once, each in its own HTTP thread)."""

    def __init__(self, inner, engine):
        self.inner, self.engine = inner, engine

    def put(self, item, *a, **k):
        return self.inner.put(item, *a, **k)

    def get(self, *a, **k):
        line = self.inner.get(*a, **k)            # queue.Empty passes through (generate's 10 s heartbeat)
        con = getattr(_REQ, "con", None)
        if con is not None:
            try:
                _feed(self.engine, con, line)
            except Exception as e:                  # the console must never break a request
                print(f"[console] {type(e).__name__}: {e}", flush=True)
        return line

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _feed(eng, con, line) -> None:
    if line is None:
        con.error("the engine process ended")
    elif line.startswith(("T ", "BT ")):
        if con.t_dec0 is None:          # maya-ik2 sends no REUSED line: its first token ends the prompt read
            con.prompt_done(eng.last_reused, (time.time() - con.t0) * 1000.0)
        con.token()
    elif line.startswith("BDONE "):                                   # a batch slot's end: "BDONE slot n finish ms"
        f = line.split()
        try:
            _acc(con, f[3], float(f[4]))
        except (IndexError, ValueError):
            pass
    elif line.startswith("RESUME "):                                  # conversation cache: exact, before reading
        eng.last_reused = int(line.split()[1])
        con.set_cache(eng.last_reused, exact=True)
    elif line.startswith("REUSED "):
        eng.last_reused = int(line.split()[1])
        con.prompt_done(eng.last_reused, (time.time() - con.t0) * 1000.0)
    elif line.startswith("PP "):
        f = line.split()
        try:
            pos, ms, tps = int(f[1]), float(f[3]), float(f[4])
        except (IndexError, ValueError):
            return
        if con.n_cache is None:            # tok/s = (pos - reused) / ms  ->  reused = pos - tok/s * ms
            con.set_cache(max(0, round(pos - tps * ms / 1000.0)), exact=False)
        con.progress(pos, tps)
    elif line.startswith("DONE"):
        tmp = type("Done", (), {})()
        srv.StrataEngine._parse_done(tmp, line)                      # server.py's own parser, on a scratch object
        d = tmp.last
        reused = d.get("reused", eng.last_reused)
        eng.last_reused = reused
        if getattr(eng, "batch", 0):         # parallel: maybe only moved into a slot; printed at the request's end
            _acc(con, d["finish"], d["decode_ms"], d["prompt_ms"], reused, d.get("drafts_accepted"),
                 d.get("drafts_offered"), d.get("hits", 0), d.get("lookups", 0))
            return
        notes = []
        if d.get("lookups"):
            notes.append(f"experts {100.0 * d.get('hits', 0) / d['lookups']:.0f}% in VRAM")
        if con.cancel_seen:
            notes.append("client gone, engine stopped" if d["finish"] == "cancel" else
                         "client gone, engine ran on to DONE")
        con.finish(d["prompt_ms"], reused, d["decode_ms"], d["generated"], d["finish"],
                   d.get("drafts_accepted"), d.get("drafts_offered"), note=" | ".join(notes))
    elif line.startswith("ERR"):
        con.error(line[4:].strip())


def _acc(con, finish, decode_ms, prompt_ms=None, reused=None, d_acc=None, d_off=None, hits=0, lookups=0) -> None:
    """Parallel mode: one request's DONE/BDONE figures, summed over its solo and slot segments."""
    a = con.__dict__.setdefault("acc", {"finish": "stop", "decode_ms": 0.0, "prompt_ms": None, "reused": None,
                                        "d_acc": None, "d_off": None, "hits": 0, "lookups": 0})
    a["finish"] = finish
    a["decode_ms"] += float(decode_ms or 0)
    if a["prompt_ms"] is None and prompt_ms is not None:
        a["prompt_ms"], a["reused"] = float(prompt_ms), reused
    if d_acc is not None and d_off is not None:
        a["d_acc"], a["d_off"] = (a["d_acc"] or 0) + d_acc, (a["d_off"] or 0) + d_off
    a["hits"] += hits or 0
    a["lookups"] += lookups or 0


def _finish_acc(con) -> None:
    a = getattr(con, "acc", None)
    if a is None or con.closed:
        return
    notes = []
    if a["lookups"]:
        notes.append(f"experts {100.0 * a['hits'] / a['lookups']:.0f}% in VRAM")
    if con.cancel_seen:
        notes.append("client gone, engine stopped" if a["finish"] == "cancel" else "client gone, engine ran on to DONE")
    reused = a["reused"] if a["reused"] is not None else (con.n_cache or 0)
    pms = a["prompt_ms"] if a["prompt_ms"] is not None else (con.prompt_ms or 0.0)
    con.finish(pms, reused, a["decode_ms"], con.n_gen, a["finish"], a["d_acc"], a["d_off"], note=" | ".join(notes))


def _hook_engine() -> None:
    E = srv.StrataEngine
    init0, gen0 = E.__init__, E.generate

    def __init__(self, exe, args, *a, **k):
        init0(self, exe, args, *a, **k)          # restart() calls __init__ again: the hooks come back with it
        self.live, self.last_reused = None, 0
        self.spec_label = spec_label(list(args))
        self.draft_name = "MTP" if self.spec_label != "none" else None
        self.lines = _TapQueue(self.lines, self)
        if getattr(self, "slot_q", None):       # "parallel": the slots' BT/BDONE lines (the pump indexes this list)
            self.slot_q[:] = [_TapQueue(q, self) for q in self.slot_q]

    def generate(self, ids, max_new, sampling, cancel, *a, **k):
        ctx = getattr(_REQ, "console", None)
        task, worker, waiter = ctx if ctx else (cv.next_task(), None, None)
        if waiter is not None:                   # generate runs once the request holds the FIFO: no longer queued
            waiter.done()
        con = LlamaConsole(task, self.max_context, len(ids), getattr(self, "draft_name", None), worker=worker)
        con.cancel_seen = False
        self.live, self.last_reused = con, 0
        prev, _REQ.con = getattr(_REQ, "con", None), con
        con.launch()
        inner = gen0(self, ids, max_new, sampling, cancel, *a, **k)
        try:
            for t in inner:
                yield t
        finally:
            # the consumer stopped early: a cancel says so before the engine drains to DONE (a stop-token break at
            # the end of the turn is no cancel)
            if cancel.is_set() and not con.cancel_seen and not con.closed:
                con.cancel_seen = True
                con.cancelled("client gone; stopping the engine" if self.can_stop else
                              "client gone; this engine has no STOP, it runs on to DONE")
            try:
                inner.close()                    # server.py's STOP + drain; the tap still sees DONE
            finally:
                _REQ.con = prev
                _finish_acc(con)                 # parallel: the request's one finish line
                con.abort()                      # no-op when finish() or error() already printed

    E.__init__, E.generate = __init__, generate


def _hook_service() -> None:
    S = srv.Service
    run0, note0 = S.run, S._note

    def run(self, ids, *a, **k):
        _ask_gate(self)                          # before run0 takes the FIFO / the control lock (see _ask_gate)
        task, worker = cv.next_task(), getattr(_REQ, "worker", None)
        with self.status_lock:
            ahead = self.status["queued"] + 1    # the running request + those queued before this one
        waiter = cv.Waiting(task, worker, f"(one request at a time; {ahead} ahead)") \
            if self.fifo.locked() else None
        _REQ.console = (task, worker, waiter)
        try:
            yield from run0(self, ids, *a, **k)
        finally:
            _REQ.console = None
            if waiter is not None:               # left while still queued (idempotent otherwise)
                waiter.done()

    def _note(self, n, evs, *a, **k):
        note0(self, n, evs, *a, **k)
        con = getattr(_REQ, "con", None)
        if con is not None and not con.closed:
            st = k.get("st", a[0] if a else None)   # parallel: this request's own status, else the service's
            st = st if isinstance(st, dict) else self.status   # maya-ik2 passes its RequestStat; the phase is in status
            con.phase = str(st.get("phase") or "").replace("writing a tool call", "tool call")

    vram0 = getattr(S, "vram", None)         # Strata only: maya-ik2's Service has no POST /v1/vram

    def vram(self, *a, **k):
        out = vram0(self, *a, **k)
        if out.get("status") == "ok":
            cache_gib = (out.get("expert_cache_mib") or 0) / 1024
            full_gib = (out.get("expert_cache_full_mib") or 0) / 1024
            print(f"[strata] {time.strftime('%H:%M:%S')}  expert cache resized: {cache_gib:.1f} of {full_gib:.1f} GiB "
                  f"({out.get('expert_slots') or 0:,} of {out.get('expert_slots_full') or 0:,} experts), "
                  f"{out.get('vram_free_mib') or 0:,} MiB of VRAM free", flush=True)
        return out

    S.run, S._note = run, _note
    if vram0 is not None:
        S.vram = vram
    S._progress = lambda self, last_print, *a, **k: last_print     # the console shows the progress


def _hook_messages() -> None:
    def tapped(fn):
        def wrapper(*a, **k):
            out = fn(*a, **k)
            try:
                _REQ.worker = cv.worker_for(out[0])            # the console's letter for this conversation
            except Exception:
                _REQ.worker = None
            return out
        return wrapper
    srv.openai_to_messages = tapped(srv.openai_to_messages)       # the handlers look these up in server.py's globals
    srv.anthropic_to_messages = tapped(srv.anthropic_to_messages)


def _hook_handler() -> None:
    make0 = srv.make_handler

    def make_handler(svc):
        h = make0(svc)
        h.timeout = 120      # per-send/recv socket timeout: a client that stops reading must not hold the FIFO forever
        return h
    srv.make_handler = make_handler


def _hook_print() -> None:
    import builtins

    def quiet_print(*a, **k):
        # server.py's "done:" line (the console prints its own) and its VRAM line (see _hook_service)
        msg = a[0] if a and isinstance(a[0], str) else ""
        if msg.startswith(("[strata] done: ", "[strata] VRAM: ", "[maya] done: ", "[maya] VRAM: ")):
            return
        builtins.print(*a, **k)
    srv.print = quiet_print                      # a module global shadows the builtin for server.py only


GATE_URL = "http://127.0.0.1:8081"   # optional ComfyUI VRAM gate URL
ASK_TIMEOUT_S = 30                   # most a request waits for the gate's grow-back
ASK_GAP_S = 15                       # after an ask that did not grow the cache (ComfyUI rendering), not again sooner
ASK_MIN_RESERVE_MIB = 65536          # a reserve this big is "give the cache's VRAM back" (the gate sends 1 TiB), no tuning

_ask = {"lock": threading.Lock(), "done": None, "at": -1e9}   # done: the Event of the ask in flight; at: when one ended


def _cache_shrunk(svc) -> bool:
    """In-process and cheap (two attribute reads): the last POST /v1/vram asked for the cache's VRAM back and the
    engine's own figures say the cache is smaller than full.  False when either is not known (nothing was resized, the
    engine was not asked, a non-Strata engine)."""
    reserve = getattr(svc, "vram_reserve", None)
    if reserve is None or reserve < ASK_MIN_RESERVE_MIB:
        return False
    v = (getattr(svc.engine, "info", None) or {}).get("vram")
    if not isinstance(v, dict):
        return False
    cache, full = v.get("expert_cache_mib"), v.get("expert_cache_full_mib")
    return isinstance(cache, int) and isinstance(full, int) and cache < full


def _ask_gate(svc) -> None:
    """A generation request arrived: if the expert cache is shrunk (a render gave it away), have the gate grow it back
    now (POST /gate/prepare, which unloads ComfyUI, waits for the VRAM and sends POST /v1/vram) instead of running
    the first minute at the small cache.  Must be called while the request holds NO lock: that POST /v1/vram takes
    svc.fifo and the engine's ctl lock, so a caller holding one would wait for the gate while the gate waits for it.
    One arrival asks; the ones that come while it waits for the same answer; a failed or slow gate changes nothing."""
    if not _cache_shrunk(svc):
        return                                   # the normal case: nothing else is paid
    with _ask["lock"]:
        done = _ask["done"]
        mine = done is None
        if mine:
            if time.monotonic() - _ask["at"] < ASK_GAP_S:
                return
            done = _ask["done"] = threading.Event()
    if not mine:
        done.wait(ASK_TIMEOUT_S + 2)
        return
    t0 = time.monotonic()
    print(f"[strata] {time.strftime('%H:%M:%S')}  a request arrived while the expert cache is shrunk; asking the "
          "ComfyUI gate for the GPU back ...", flush=True)
    try:
        req = urllib.request.Request(GATE_URL + "/gate/prepare", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=ASK_TIMEOUT_S) as r:
            out = json.loads(r.read())
        print(f"[strata] {time.strftime('%H:%M:%S')}  the gate answered: {out.get('status')} (cache "
              f"{out.get('cache_mib')} of {out.get('cache_full_mib')} MiB), {time.monotonic() - t0:.1f}s", flush=True)
    except Exception as e:                       # gate off, slow or broken: the request runs as before
        print(f"[strata] {time.strftime('%H:%M:%S')}  the ComfyUI gate did not answer ({type(e).__name__}: {e}); "
              "carrying on", flush=True)
    finally:
        with _ask["lock"]:
            _ask["done"], _ask["at"] = None, time.monotonic()
        done.set()


HEAL_SPARE_MIB = 3072     # free VRAM above the engine's reserve, while idle, that says the cache could be bigger
HEAL_IDLE_S = 120         # only this long after the last request
HEAL_GAP_S = 1800         # at most one heal restart per this many seconds
COMFY_URL = "http://127.0.0.1:8188"


def _comfy_busy() -> bool:
    try:
        with urllib.request.urlopen(COMFY_URL + "/queue", timeout=3) as r:
            q = json.loads(r.read())
        return bool(q.get("queue_running")) or bool(q.get("queue_pending"))
    except Exception:
        return False                             # ComfyUI off: nothing of its can be loading


def _heal_loop(svc) -> None:
    args = list(svc.engine.spawn[1])

    def val(flag):
        return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None
    if not str(val("--expert-cache") or "").startswith("auto"):
        return                                   # a fixed cache size is the user's choice: nothing to heal
    reserve = int(val("--vram-reserve-mib") or 1500)
    stuck_at, healed_at = None, 0.0              # a size a heal could not improve on, and when the last heal ran

    def idle() -> bool:
        with svc.status_lock:
            if svc.status.get("busy") or svc.status.get("queued"):
                return False
        last = svc.last_request_at or svc.started_at
        resized = getattr(svc, "vram_reserve", None) is not None   # POST /v1/vram: the user's choice, not a stuck size
        return (svc.engine.alive() and not resized and time.time() - last >= HEAL_IDLE_S)

    while True:
        time.sleep(30)
        try:
            if not idle() or time.time() - healed_at < HEAL_GAP_S:
                continue
            slots = svc.engine.info.get("expert_slots")
            if not slots or slots == stuck_at:   # a heal already came back this size: the card can't do better
                continue
            free = svc.free_vram_mib()
            if free is None or free < reserve + HEAL_SPARE_MIB or _comfy_busy():
                continue
            if not svc.fifo.acquire(blocking=False):
                continue
            try:
                if not idle():                   # a request got in between
                    continue
                healed_at = time.time()
                print(f"[strata] {time.strftime('%H:%M:%S')}  the expert cache is smaller than the card allows "
                      f"({slots:,} experts, {free:,} MiB of VRAM free while idle); starting the engine again to "
                      "size it on the free card (about a minute) ...", flush=True)
                try:
                    svc.engine.restart()
                except Exception as e:           # the next request starts it again, as after any engine death
                    print(f"[strata] the engine did not start again ({e}); the next request tries again",
                          flush=True)
                    continue
                now = svc.engine.info.get("expert_slots") or 0
                print(f"[strata] {time.strftime('%H:%M:%S')}  expert cache now {now:,} experts (was {slots:,})",
                      flush=True)
                if now <= slots:                 # no gain: the card can't do better, don't try this size again
                    stuck_at = now
            finally:
                svc.fifo.release()
        except Exception as e:                   # the heal must never take the server down
            print(f"[console] cache heal: {type(e).__name__}: {e}", flush=True)


def _hook_heal() -> None:
    S = srv.Service
    init0 = S.__init__

    def __init__(self, *a, **k):
        init0(self, *a, **k)
        if isinstance(self.engine, srv.StrataEngine):
            threading.Thread(target=_heal_loop, args=(self,), daemon=True, name="cache-heal").start()

    S.__init__ = __init__


def install() -> None:
    for name, hook in (("engine", _hook_engine), ("service", _hook_service), ("messages", _hook_messages),
                       ("handler", _hook_handler), ("print", _hook_print), ("heal", _hook_heal)):
        try:
            hook()
        except Exception as e:
            _warn(name, e)


if __name__ == "__main__":
    install()
    sys.exit(srv.main())
