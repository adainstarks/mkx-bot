# ham_run.py LOGFILE SCRIPT [ARGS...]: run one of the repo's Python scripts in Windows Python inside MKX's Proton
# prefix on Hamilton (docs/HEADLESS_HAMILTON.md, "Copies without the Play button").
# - stdout and stderr go to LOGFILE: the program has no console a Linux process can read.
# - the script's own folder goes first on sys.path, as for `python script.py`: the embeddable Python's ._pth file
#   leaves it out.
# - HAM_CWD (environment): the folder to run in, e.g. the repo for train.py, whose shared arguments
#   (ops/common_args.txt) name files relative to it, as on the PC.
import os
import runpy
import sys
import time
from pathlib import Path

log = open(sys.argv[1], "a", buffering=1, encoding="utf-8", errors="replace")
sys.stdout = sys.stderr = log
script = Path(sys.argv[2])
sys.argv = [str(script)] + sys.argv[3:]
sys.path.insert(0, str(script.parent))
if os.environ.get("HAM_CWD"):
    os.chdir(os.environ["HAM_CWD"])
print(time.strftime("%H:%M:%S"), "ham_run:", " ".join(sys.argv), flush=True)
try:
    runpy.run_path(str(script), run_name="__main__")
except SystemExit as e:
    print(time.strftime("%H:%M:%S"), "ham_run: exit", e.code, flush=True)
    raise
except BaseException:
    import traceback
    traceback.print_exc()
    raise
