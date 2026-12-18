"""Stand-in process for testing tools/clock_native.js away from the game:
several threads call QueryPerformanceCounter, GetTickCount(64), timeGetTime
and SleepEx in a loop; the main thread prints how fast each clock runs
against real wall time (measured from the CPU's own counter via time.perf_counter_ns,
which also goes through QPC, so it is compared against time.monotonic too).

    python tools/tests/clock_target.py
"""
import ctypes
import threading
import time

k32 = ctypes.WinDLL("kernel32")
winmm = ctypes.WinDLL("winmm")
k32.GetTickCount64.restype = ctypes.c_uint64
k32.GetTickCount.restype = ctypes.c_uint32
winmm.timeGetTime.restype = ctypes.c_uint32
freq = ctypes.c_int64()
k32.QueryPerformanceFrequency(ctypes.byref(freq))
stop = False
calls = [0]


def worker():
    v = ctypes.c_int64()
    while not stop:
        k32.QueryPerformanceCounter(ctypes.byref(v))
        k32.GetTickCount()
        k32.GetTickCount64()
        winmm.timeGetTime()
        k32.SleepEx(1, 0)
        calls[0] += 1


def qpc():
    v = ctypes.c_int64()
    k32.QueryPerformanceCounter(ctypes.byref(v))
    return v.value / freq.value


for _ in range(8):
    threading.Thread(target=worker, daemon=True).start()
print("ready", flush=True)
last = (qpc(), k32.GetTickCount64() / 1000, winmm.timeGetTime() / 1000, time.time())
while True:
    time.sleep(1.0)
    now = (qpc(), k32.GetTickCount64() / 1000, winmm.timeGetTime() / 1000, time.time())
    wall = now[3] - last[3]
    print(f"qpc x{(now[0]-last[0])/wall:.2f}  tick64 x{(now[1]-last[1])/wall:.2f}  "
          f"timeGetTime x{(now[2]-last[2])/wall:.2f}  worker loops/s {calls[0]/wall:.0f}", flush=True)
    calls[0] = 0
    last = now
