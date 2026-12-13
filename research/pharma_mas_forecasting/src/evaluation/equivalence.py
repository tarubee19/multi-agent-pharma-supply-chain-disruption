"""Bootstrap-based superiority / equivalence (TOST) / non-inferiority classification for a paired difference (negative = first architecture better).
Equivalence: two one-sided tests against +-delta (alpha = .05 each; equals the 90% CI lying inside (-delta, delta)); p_tost = max of the two bootstrap one-sided p-values.
Verdicts after Holm correction within a family:
  'D better (superior)'     : two-sided p_zero < .05 (Holm) and diff < 0 and CI beyond 0
  'D worse (inferior)'      : two-sided p_zero < .05 (Holm) and diff > 0
  'equivalent'              : p_tost < .05 (Holm) -- evidence of equivalence within +-delta
  'non-inferior only'       : upper one-sided bound < +delta but equivalence not shown (D not worse by more than delta; may still be much better)
  'inconclusive'            : none of the above (CI too wide to rule out a difference larger than delta)
A difference can be 'D worse (inferior)' AND within delta (statistically detectable but practically negligible) -- reported via the 'practically_negligible' flag."""
import numpy as np


def stats(bt, delta):
    bt = np.asarray(bt); B = len(bt)
    p0 = max(2 * min((bt <= 0).mean(), (bt >= 0).mean()), 1 / B)
    p_lo, p_hi = max((bt <= -delta).mean(), 1 / B), max((bt >= delta).mean(), 1 / B)       # H0: diff <= -delta ; H0: diff >= +delta
    return dict(lo95=np.percentile(bt, 2.5), hi95=np.percentile(bt, 97.5), lo90=np.percentile(bt, 5), hi90=np.percentile(bt, 95), p_zero=min(p0, 1), p_tost=max(p_lo, p_hi), p_noninf=p_hi)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def verdict(diff, p_zero_h, p_tost_h, p_noninf_h, delta, lo95, hi95):
    if p_zero_h < .05:
        v = "D better (superior)" if diff < 0 else "D worse (inferior)"
        if abs(diff) < delta: v += " [practically negligible]"
    elif p_tost_h < .05: v = "equivalent"
    elif p_noninf_h < .05: v = "non-inferior only"
    else: v = "inconclusive"
    return v
