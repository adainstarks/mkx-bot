"""Checks for mkx/tick.py (12-12, docs/PARTNERS.md), two processes, no game:

- a follower that keeps up sees every publish once, in order, with the frame the host published; the host met it
  every frame (none late), and a frame number that goes back (a new round) is still a new publish
- the time a frame's hand-over takes (host side), with the follower doing 0.3 ms of work a frame
- a follower that stops answering: the host waits WAIT on each of the next GONE frames, then goes on alone; when it
  answers again the host waits for it again
- no follower: the host never waits

    python tools/test_tick.py
"""
import multiprocessing as mp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.tick import TickFollower, TickHost  # noqa: E402

FAILS = []
N = 3000


def check(name, ok, info=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({info})" if info else ""))
    if not ok:
        FAILS.append(name)


def follower(name, q, n, work, stop_after):
    f = TickFollower(name)
    q.put("ready")
    seen = []
    k = 0
    while k < n:
        fr = f.wait(5.0)
        if fr is None:
            break
        seen.append((f.seq, fr))
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < work:
            pass
        k += 1
        if stop_after and k == stop_after:
            time.sleep(1.0)                 # stops answering for a second
        f.done()
    q.put((seen, f.skipped))
    f.close()


def main():
    name = f"mkx_tick_test_{int(time.time() * 1000) % 100000}"
    host = TickHost(name)
    q = mp.Queue()
    p = mp.Process(target=follower, args=(name, q, N, 0.0003, 0))
    p.start()
    q.get(timeout=30)
    time.sleep(0.2)
    t0 = time.perf_counter()
    frames = [100 + i if i < N // 2 else 5 + i - N // 2 for i in range(N)]     # a new round halfway: frames go back
    for fr in frames:
        host.frame(SimpleNamespace(frame=fr))
    dt = time.perf_counter() - t0
    seen, skipped = q.get(timeout=30)
    p.join(10)
    check("the follower saw every publish once, in order", [x[0] for x in seen] == list(range(seen[0][0], seen[0][0] + N))
          and skipped == 0, f"{len(seen)} seen, skipped {skipped}")
    check("with the frame published (a new round's lower frames too)", [x[1] for x in seen] == frames)
    st = host.stats()
    check("the host met it every frame", st["tick_met"] == N and st["tick_late"] == 0 and st["tick_alone"] == 0, str(st))
    print(f"     a frame's hand-over: {1000 * dt / N:.3f} ms with 0.3 ms of work on the other side ({st['tick_wait_ms']} ms waited)")
    check("a frame's hand-over under 1.5 ms", 1000 * dt / N < 1.5)

    # a follower that stops answering for a second after 200 frames
    host = TickHost(name)
    p = mp.Process(target=follower, args=(name, q, 600, 0.0, 200))
    p.start()
    q.get(timeout=30)
    time.sleep(0.2)
    t0 = time.perf_counter()
    for i in range(2000):
        host.frame(SimpleNamespace(frame=i))
        if host.met >= 590:
            break
        time.sleep(0.001)
    seen, skipped = q.get(timeout=30)
    p.join(10)
    st = host.stats()
    check(f"a silent follower: late on {TickHost.GONE} frames, then the host goes on alone",
          st["tick_late"] == TickHost.GONE and st["tick_alone"] > 50, str(st))
    check("it answers again: the host waits for it again", st["tick_met"] >= 590 and skipped > 0,
          f"met {st['tick_met']}, the follower skipped {skipped}")

    # no follower at all
    host = TickHost(name + "_none")
    t0 = time.perf_counter()
    for i in range(200):
        host.frame(SimpleNamespace(frame=i))
    check("no follower: never waits", host.alone == 200 and time.perf_counter() - t0 < 0.1, str(host.stats()))
    print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
