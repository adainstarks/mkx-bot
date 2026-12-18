// Native (C, compiled in the game by Frida's CModule) version of the clock hook:
// time appears to pass `speed` times faster inside this copy. The JS version
// ran a script callback on every time query from ~70 threads, which capped a
// copy at ~360 fight frames/s (6x) and collapsed at 12x (12-03).
//
// Clock state lives in memory allocated here and handed to the C code as an
// extern symbol: Frida maps CModule code and its static data read-only, so
// the first version, which kept its state in C statics, crashed the game on
// the first clock call (12-03, reproduced in tools/tests/clock_target.py).
//
// Speed is a double in shared memory (`speed_target`). Each clock re-bases
// itself the first time it sees a new value, under a sequence lock (one
// thread re-bases, the others spin for those few nanoseconds; readers never
// write), so time never jumps backwards (a backwards jump made the game
// ignore controllers).
//
// MK10.exe imports QueryPerformanceCounter (KERNEL32 -> ntdll
// RtlQueryPerformanceCounter, hooked there), GetTickCount from KERNEL32 (its
// own copy, not a forwarder to KERNELBASE, so both are hooked), timeGetTime
// from WINMM, and Sleep (KERNELBASE Sleep -> SleepEx).
var code = `
#include <gum/guminterceptor.h>

typedef struct {
    volatile gint64 seq;            /* even: stable, odd: being re-based */
    volatile gint64 base_real, base_fake;
    volatile double speed;
    volatile gint64 init;
    gint64 pad[3];
} Clock;

extern volatile double speed_target;
extern Clock clocks[4];             /* 0 qpc, 1 GetTickCount, 2 GetTickCount64, 3 timeGetTime */

static int cas64(volatile gint64 * p, gint64 old, gint64 nv) {
    gint64 prev;
    __asm__ __volatile__("lock; cmpxchgq %2, %1" : "=a"(prev), "+m"(*p) : "r"(nv), "0"(old) : "memory");
    return prev == old;
}

static gint64 fake(Clock * c, gint64 real) {
    for (;;) {
        gint64 s = c->seq;
        if (s & 1) { __asm__ __volatile__("pause"); continue; }
        double t = speed_target;
        if (!c->init || t != c->speed) {
            if (!cas64(&c->seq, s, s + 1)) continue;
            if (!c->init) {
                c->base_real = real; c->base_fake = real; c->speed = t; c->init = 1;
            } else {
                c->base_fake = c->base_fake + (gint64) ((double) (real - c->base_real) * c->speed);
                c->base_real = real;
                c->speed = t;
            }
            gint64 v = c->base_fake;
            c->seq = s + 2;
            return v;
        }
        gint64 br = c->base_real, bf = c->base_fake;
        double sp = c->speed;
        if (c->seq != s) continue;
        return bf + (gint64) ((double) (real - br) * sp);
    }
}

typedef struct { gint64 * out; } QpcData;

void qpc_enter(GumInvocationContext * ic) {
    QpcData * d = GUM_IC_GET_INVOCATION_DATA(ic, QpcData);
    d->out = (gint64 *) gum_invocation_context_get_nth_argument(ic, 0);
}

void qpc_leave(GumInvocationContext * ic) {
    QpcData * d = GUM_IC_GET_INVOCATION_DATA(ic, QpcData);
    if (d->out != NULL) *d->out = fake(&clocks[0], *d->out);
}

void tick32_leave(GumInvocationContext * ic) {
    guint32 real = (guint32) (gsize) gum_invocation_context_get_return_value(ic);
    gum_invocation_context_replace_return_value(ic, (gpointer) (gsize) (guint32) fake(&clocks[1], (gint64) real));
}

void tick64_leave(GumInvocationContext * ic) {
    guint64 real = (guint64) (gsize) gum_invocation_context_get_return_value(ic);
    gum_invocation_context_replace_return_value(ic, (gpointer) (gsize) fake(&clocks[2], (gint64) real));
}

void tgt_leave(GumInvocationContext * ic) {
    guint32 real = (guint32) (gsize) gum_invocation_context_get_return_value(ic);
    gum_invocation_context_replace_return_value(ic, (gpointer) (gsize) (guint32) fake(&clocks[3], (gint64) real));
}

void sleep_enter(GumInvocationContext * ic) {
    guint32 ms = (guint32) (gsize) gum_invocation_context_get_nth_argument(ic, 0);
    double t = speed_target;
    if (t > 1.0 && ms != 0xFFFFFFFF && ms > 0) {
        guint32 n = (guint32) ((double) ms / t);
        gum_invocation_context_replace_nth_argument(ic, 0, (gpointer) (gsize) n);
    }
}
`;
var speedMem = Memory.alloc(8);
speedMem.writeDouble(1.0);
var clockMem = Memory.alloc(4 * 64);
for (var i = 0; i < 4 * 64; i += 8) clockMem.add(i).writeS64(0);
var cm = new CModule(code, { speed_target: speedMem, clocks: clockMem });
globalThis.keepCM = cm;
globalThis.keepMem = [speedMem, clockMem];
var HOOKS = '%HOOKS%'.split(',');
function want(n) { return HOOKS.indexOf('all') >= 0 || HOOKS.indexOf(n) >= 0; }
var ntdll = Process.getModuleByName('ntdll.dll');
var kb = Process.getModuleByName('KERNELBASE.dll');
var k32 = Process.getModuleByName('KERNEL32.DLL');
if (want('qpc')) Interceptor.attach(ntdll.getExportByName('RtlQueryPerformanceCounter'), { onEnter: cm.qpc_enter, onLeave: cm.qpc_leave });
if (want('tick')) {
    Interceptor.attach(kb.getExportByName('GetTickCount'), { onLeave: cm.tick32_leave });
    Interceptor.attach(k32.getExportByName('GetTickCount'), { onLeave: cm.tick32_leave });
}
if (want('tick64')) {
    Interceptor.attach(kb.getExportByName('GetTickCount64'), { onLeave: cm.tick64_leave });
    Interceptor.attach(k32.getExportByName('GetTickCount64'), { onLeave: cm.tick64_leave });
}
if (want('tgt')) {
    var wm = Process.findModuleByName('WINMM.dll');
    if (wm) Interceptor.attach(wm.getExportByName('timeGetTime'), { onLeave: cm.tgt_leave });
}
if (want('sleep')) Interceptor.attach(kb.getExportByName('SleepEx'), { onEnter: cm.sleep_enter });
Process.setExceptionHandler(function (d) {
    if (d.type === 'system') return false;   // C++ throws / RaiseException the game handles itself
    var m = Process.findModuleByAddress(d.address);
    send({crash: d.type, at: d.address.toString(), module: m ? m.name + '+' + d.address.sub(m.base) : null,
          mem: d.memory ? d.memory.operation + ' ' + d.memory.address : null});
    return false;
});
recv('cmd', function onCmd(m) {
    if (m.speed !== undefined) speedMem.writeDouble(m.speed);
    send({speed: speedMem.readDouble()});
    recv('cmd', onCmd);
});
send({native_clock: 'in', hooks: HOOKS});
