// A training copy's "am I online?" answer, cached for 2 s (tools/launch_copy.py --net-cache; 12-14, Hamilton).
// OnlineWin32Platform::DoWork (PDB) asks WinINet every frame (MK10:140b4e641 -> InternetGetConnectedState ->
// InternetGetConnectedStateExW). Under Wine (Proton) each answer costs ~20 device I/O calls to the network driver
// in winedevice.exe, ~4.5 ms of its time, and the game waits for them: a copy topped out at ~180 fight frames/s at
// speeds 8 and 16 (winedevice 77% of a core). Cached: 480/s at speed 8, 815/s at speed 16, winedevice idle.
// The real call still runs every 2 s of real time (KUSER_SHARED_DATA.InterruptTime); a call that asks for the
// connection's name always goes through. Loaded with the late hooks (WININET.dll is in by then).
var wi = Process.findModuleByName('WININET.dll');
if (wi === null) {
    send({net_cache: 'WININET.dll not loaded: not cached'});
} else {
    var code = `
#include <glib.h>
typedef int (*ExW)(guint32 * status, gunichar2 * name, guint32 len, guint32 reserved);
extern volatile gint64 net_cache[4];   /* 0: time of the last real call (100 ns), 1: its result, 2: its status, 3: calls */
extern volatile gpointer net_orig;
int net_state(guint32 * status, gunichar2 * name, guint32 len, guint32 reserved) {
    guint64 t = *(volatile guint64 *) 0x7FFE0008ULL;      /* KUSER_SHARED_DATA.InterruptTime: real time, 100 ns */
    net_cache[3] = net_cache[3] + 1;
    if (name != NULL || net_cache[3] == 1 || t - (guint64) net_cache[0] > 20000000ULL) {
        guint32 s = 0;
        int r = ((ExW) net_orig)(&s, name, len, reserved);
        if (name == NULL) { net_cache[1] = r; net_cache[2] = s; net_cache[0] = (gint64) t; }
        if (status != NULL) *status = s;
        return r;
    }
    if (status != NULL) *status = (guint32) net_cache[2];
    return (int) net_cache[1];
}
`;
    var cache = Memory.alloc(32);
    for (var i = 0; i < 32; i += 8) cache.add(i).writeS64(0);
    var origSlot = Memory.alloc(8);
    var cm = new CModule(code, {net_cache: cache, net_orig: origSlot});
    globalThis.keepNet = [cm, cache, origSlot];
    origSlot.writePointer(Interceptor.replaceFast(wi.getExportByName('InternetGetConnectedStateExW'), cm.net_state));
    send({net_cache: 'in'});
    setTimeout(function () {
        send({net_cache: {calls_in_first_s: cache.add(24).readS64().toNumber(), online: cache.add(8).readS64().toNumber(),
                          status: '0x' + cache.add(16).readS64().toNumber().toString(16)}});
    }, 1000);
}
