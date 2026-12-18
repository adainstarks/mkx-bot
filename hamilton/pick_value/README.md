# The pick-value model (12-11, train.py --value-gate)

What each kind of pick is worth against people in a given state: net damage over the next 120 frames, in % of a life bar.
Four small networks (mkx/pick_value.py reads them), trained first on the copies' picks against the CPU, then on the online
picks only; judged on online sessions left out (6 folds, the newest session is a fold of its own).

On Hamilton, in /projects/was4g/mkx/hv with the bot's `mkx` and `data/moves` next to it:

    python build.py ../data/runs names.json on3.npz 1205 1299 online 100000 16     # one row a decision: observation,
    python build.py ../data/runs names.json cp3.npz 1205 1299 copies 6000 16       # fight memory, dealt / taken after it
    python gate.py on3.npz cp3.npz g.npz 120 1 adj.npz      # GPU, ~8 min: 1 = with the fight memory, adj.npz optional
    python evaluate.py g.npz                                # doubly robust worth of the gate, per margin

On the PC: `outcomes.py` writes adj.npz (the online picks' outcomes as they would be with the exact punishes: every unsafe
blocked move or miss that the punish table answers counts as punished), `g_net.npz`, packed, is
`weights/pick_value/latest.npz`. `misslen.py` measures his missed attacks (for tools/build_miss_measured.py).
