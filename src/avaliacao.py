"""Calibração e cobertura x risco, iguais para as três redes. Limiar e temperatura saem só da validação."""
import numpy as np
import torch
import torch.nn.functional as F


def ece(conf, acerto, faixas=10):
    conf, acerto = np.asarray(conf), np.asarray(acerto, dtype=float)
    lim = np.linspace(0, 1, faixas + 1); e, pts = 0.0, []
    for lo, hi in zip(lim[:-1], lim[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acerto[m].mean() - conf[m].mean()); pts.append((conf[m].mean(), acerto[m].mean()))
    return e, np.array(pts).reshape(-1, 2)


def temperatura(logits, y):
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def f():
        opt.zero_grad(); l = F.cross_entropy(logits / log_t.exp(), y); l.backward(); return l
    opt.step(f)
    return log_t.exp().item()


def curva(conf, acerto):
    """Cobertura, risco e confiança do último aceito. Só pontos que um limiar consegue produzir (sem cortar empates)."""
    conf = np.asarray(conf, dtype=float); o = np.argsort(-conf, kind="stable")
    c, a = conf[o], np.asarray(acerto, dtype=float)[o]
    n = np.arange(1, len(c) + 1)
    fim = np.append(c[1:] != c[:-1], True)
    return (n / len(c))[fim], (1 - np.cumsum(a) / n)[fim], c[fim]


def limiar(conf, acerto, risco_max):
    """Menor limiar (maior cobertura) com risco <= risco_max; inf se nenhum serve."""
    _, r, l = curva(conf, acerto); ok = np.where(r <= risco_max)[0]
    return float(l[ok[-1]]) if len(ok) else float("inf")


def aplicar(conf, acerto, tau):
    m = np.asarray(conf, dtype=float) >= tau
    return m.mean(), (1 - np.asarray(acerto, dtype=float)[m].mean()) if m.any() else float("nan")


_c, _a = [.9, .8, .7, .6], [1, 1, 0, 1]
assert limiar(_c, _a, 0.0) == .8 and limiar(_c, _a, .25) == .6 and limiar([.9], [0], .05) == float("inf")
assert limiar([.9, .9], [1, 0], 0.0) == float("inf")  # empate: não dá para aceitar só o certo
