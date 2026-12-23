"""Level of play: adjust the model's chance of making, and with it the trick distribution, to the level of the declaring
side and of the defenders.

The models are trained on vugraph and are somewhat too sure of themselves, also on new vugraph tables (calibration slope
about 0.84 for v9 before the lead). At weaker tables results stray further from double dummy (slope about 0.70 in
U16/U21/U26W youth events). bench/level_fit_v2.py measures, per pair (vugraph) or team (WBF), how close its tables end to
v9's expectation before the lead, from its other deals only, and fits per model and question a layer on the chance of
making:

    logit p' = a0 + a1 (q_decl - q_def) + a2 adv_d + a3 adv_f + a4 MP + a5 BAM + (b0 + b1 qbar + b2 MP + b3 BAM) logit p

q is the quality of a side; adv_d and adv_f (a side's average gain in tricks as declarer and as defenders) follow from q.
One ranking serves every model and question, so a level means the same field before and after the lead.

Level 0-10 is a percentile over the pairs and teams in the data (vugraph 2025-26 and four WBF championships), weighted by
tables: level 7 = better than about 70% of them, 0 = the weakest (1st percentile), 10 = the best (99th percentile).
data/level.json has the guide: which kinds of teams and events sit at each level.

The trick distribution follows the adjusted chance: the outcomes that make are scaled together to p', those that go
down to 1 - p', each keeping its own shape. Expected tricks, scores and IMPs change with it.

    set_level(6, 3)                 declaring side level 6, defenders level 3 (fractions allowed); set_level(None) = off
    adjust(P, dd, need, key, scoring)   P (..., 7) -> P'; key 'a_<model>' before the lead, 'b_<model>' after a given lead
    field_input()                   v10.3: (field level, known) as model input; v10.3 is not adjusted afterwards
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, 'data', 'level.json')
CLS = np.arange(-3, 4)
EPS = 1e-6
_M = None
CURRENT = None            # (declarer level, defender level) or None
PER_SIDE = True           # v10.3 and Vkaart 3 read one field level for the table (field_input takes the mean), so the page
                          # offered one level. Vkaart 4 reads both sides (vk4.py); v10.3, before the lead, still the mean.


def model():
    global _M
    if _M is None:
        _M = json.load(open(PATH, encoding='utf-8')) if os.path.exists(PATH) else {}
    return _M


def available(key=None):
    m = model().get('models', {})
    return bool(m) if key is None else key in m


def set_level(decl=None, defence=None):
    """Both None switches the adjustment off; one None puts that side in the middle (5)."""
    global CURRENT
    CURRENT = None if decl is None and defence is None else (5.0 if decl is None else float(decl), 5.0 if defence is None else float(defence))
    return CURRENT


def q_of(level):
    lv = model()['levels']; xs = sorted(int(k) for k in lv)
    return float(np.interp(float(level), xs, [lv[str(x)] for x in xs]))


def adjust_p(p, level, key, scoring=None):
    """Chance of making -> adjusted chance, for level (decl, def). scoring: array of 'I'/'P'/'B' (IMPs default)."""
    m = model(); b = m['models'][key]['betas']['level_v2']
    qd, qf = q_of(level[0]), q_of(level[1])
    ad = m['adv_d_from_q'][0] + m['adv_d_from_q'][1] * qd
    af = m['adv_f_from_q'][0] + m['adv_f_from_q'][1] * qf
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS); lp = np.log(p / (1 - p))
    sc = np.broadcast_to(np.asarray('I' if scoring is None else scoring, dtype=object), p.shape) if np.ndim(p) else np.asarray('I' if scoring is None else scoring)
    mp = np.vectorize(lambda s: str(s)[:1].upper() in ('P', 'M'))(sc).astype(float)
    bam = np.vectorize(lambda s: str(s)[:1].upper() == 'B')(sc).astype(float)
    z = (b[0] + b[1] * (qd - qf) + b[2] * ad + b[3] * af + b[4] * mp + b[5] * bam
         + (b[6] + b[7] * (qd + qf) / 2 + b[8] * mp + b[9] * bam) * lp)
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def adjust(P, dd, need, key, scoring=None, level=None):
    """P (..., 7) residual classes around dd (...), need (...) -> P' with the adjusted chance of making."""
    lv = level if level is not None else CURRENT
    if lv is None or not available(key):
        return P
    P = np.asarray(P, np.float64); dd = np.asarray(dd, np.float64); need = np.broadcast_to(np.asarray(need, np.float64), dd.shape)
    if scoring is not None:
        scoring = np.broadcast_to(np.asarray(scoring, dtype=object).reshape(np.shape(scoring) + (1,) * (dd.ndim - np.ndim(scoring))), dd.shape)
    mk = (dd[..., None] + CLS) >= need[..., None]
    p = (P * mk).sum(-1)
    p2 = adjust_p(p, lv, key, scoring)
    up = np.where(p > EPS, p2 / np.maximum(p, EPS), 0.0); dn = np.where(p < 1 - EPS, (1 - p2) / np.maximum(1 - p, EPS), 0.0)
    out = np.where(mk, P * up[..., None], P * dn[..., None])
    out = np.where((dd >= 0)[..., None], out, P)           # rows without a lead table (dd < 0) stay as they are
    return (out / out.sum(-1, keepdims=True)).astype(np.float32)


# v10.3 takes the field level as input (patch_groups.py: per event the mean |tricks - DD| against its expectation,
# 0 = the mean vugraph field, +1 one standard deviation stronger). The app's scale 0-10 (the guide in data/level.json)
# is mapped onto it by measurement (bench/v103/levelcal, 17 Dec 2026): for the 207 guide events (151 vugraph, 56 WBF)
# the field level as in training, DD from macroxue; that reproduces training's vugraph (0, p10 -0.87, p90 +0.90) and
# WBF (+0.20, -1.22, +1.21) spreads. Per guide level the table-weighted mean, made monotone: 1 -1.37, 2 -0.86,
# 3 -0.35, 4 +0.28, 5-8 about +0.55 to +0.60 (the measure saturates in strong fields), spread a little so each step
# still moves. 9 and 10 have no events of their own: tied to the strongest fields measured (Bermuda Bowl +0.98,
# Swedish Premier League +1.03, Polish Ekstraklasa p90 +1.24). Level 0 (the weakest U16 group, -3.3 on 481 tables)
# is set at -2.3, the p10 of all ACBL tables in training: weak club fields. One field level for the table: v10.3 has
# no separate level for declarer and defenders, so it takes their mean.
FIELD_X = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
FIELD_Y = [-2.3, -1.37, -0.86, -0.35, 0.28, 0.52, 0.57, 0.61, 0.65, 0.90, 1.20]


def field_of(level):
    return float(np.interp(float(level), FIELD_X, FIELD_Y))


def field_input(level=None):
    """(field level, known) for v10.3: (0, 0) when no level is set, as unknown events in training."""
    lv = level if level is not None else CURRENT
    if lv is None:
        return 0.0, 0.0
    return field_of((float(lv[0]) + float(lv[1])) / 2), 1.0


def describe():
    m = model()
    return dict(available=available(), current=CURRENT, per_side=PER_SIDE, guide=m.get('guide', []), validation=m.get('validation_sealed', {}),
                field=None if CURRENT is None else round(field_input()[0], 2))
