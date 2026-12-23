"""Vkaart in the app: the per-card model of Kaggle "rdd vkaart" (play_model.py with the deal features of v10) in place
of v14. rdd_play.evaluate stays as it is; only its per-deal features grow by the four v10 blocks, in the order of the
training patch (rdd/kaggle/vkaart/patch_kaart.py): after the lead table, the kleurlijn (layoutfeat), the single dummy
lines (sdline), the v9 block and the constraints (consfeat). They are computed with the same functions as v10 uses in
engine.py. The constraints are the eisen on the hidden hands that the app passes to rdd_play; hands without eisen get
no box, as in training (where boxes were dropped at random).

weights/vkaart.json switches it on:
  {"weights": "model_k_v10w.pt", "heads": 6, "layers": 4, "name": "Vkaart (k_v10w)"}
With "grp": 1 (Vkaart 3, Modal "rdd vkaart 3", 21 Dec 2026) the deal features are those of v10.3: constraint boxes
with 12 fields (consfeat103) and the field level as two context columns at the end (level.field_input), as in
rdd/kaggle/vkaart3/patch_vkaart3.py. Without "grp" (Vkaart v2) the v10 box (hcp and lengths) and no level.
Without that file, or without the weights it names, the app keeps v14 (model_B_all.pt).
"""
import json, os
import numpy as np

CONFIG = 'vkaart.json'
LAST = {}          # the settings config() read last (static_features needs 'grp')


def config(weights_dir):
    """The Vkaart settings when vkaart.json and its weights are present, else None."""
    p = os.path.join(weights_dir, CONFIG)
    if not os.path.exists(p):
        return None
    c = json.load(open(p))
    if not os.path.exists(os.path.join(weights_dir, c['weights'])):
        return None
    c.setdefault('heads', 6); c.setdefault('layers', 4); c.setdefault('name', 'Vkaart'); c.setdefault('grp', 0)
    LAST.clear(); LAST.update(c)
    return c


def static_features(orig, cons, extra=None):
    """rdd_play.static_features plus the v10 blocks; cons: the eisen per hidden hand ({seat: {'hcp': [a, b], 'S': [a, b], ...}})."""
    from .constraints import model_cons         # the eisen as v10 boxes (consbox.py), not only their top-level hcp/len
    specs = [c for c in (cons, extra) if c]      # extra: what the auction showed (bidcons.py), combined per hand
    from . import options as O                  # the settings of the loaded model (vkaart.json may have changed since)
    grp = int(((O._loaded[1] if O._loaded and O._loaded[1] else None) or LAST).get('grp', 0))   # Vkaart 3: 12-field boxes and the field level, as v10.3
    box = model_cons(*specs, ext=bool(grp))[0] if specs else None      # Vkaart v2 reads the v10 box (hcp and lengths)

    def f(df, lab):
        from .engine import LAYOUT, sdline_features, v9_features, _CF, _CF3
        import layoutfeat as VL, v9feat as VF
        VC = _CF3 if grp else _CF                # the engine's copies, with the fast _expect
        S, C, AC, AS, own = orig(df, lab)
        d = df.copy(); d['cons'] = [box] * len(d)
        S = np.concatenate([S, VL.layout_features(d, LAYOUT, lab)], 2)
        Ls, Cs, I = sdline_features(d); S = np.concatenate([S, Ls], 2); C = np.concatenate([C, Cs], 1)
        Sv, Cv = v9_features(d, I); S = np.concatenate([S, Sv], 2); C = np.concatenate([C, Cv], 1)
        lo, hi, has, _ = VC.boxes_from_specs(d)
        from . import bidfreq as BF              # Vkaart 3: expectations weighted by the auction (spec['freq'])
        Sc, Cc = (BF.features(VC, d, lo, hi, has, VF.G_['T'], VF.G_['P']) if grp else VC.features(d, lo, hi, has, VF.G_['T'], VF.G_['P'])); S = np.concatenate([S, Sc], 2); C = np.concatenate([C, Cc], 1)
        if grp:                                  # field level (level.py: the level of play set in the app, else unknown)
            from . import level as LV
            lv, known = LV.field_input()
            C = np.concatenate([C, np.tile(np.array([[lv / 2.0, known]], np.float32), (len(C), 1))], 1)
        return S.astype(np.float32), C.astype(np.float32), AC, AS, own
    return f
