"""PA RQ5: LR-QAOA (X mixer, |+>^N start) on the penalised K-of-N QUBO, exact statevector (N <= 12).

State convention and LR schedule (verified against PennyLane 0.45.1 in tests_pa.py, T6):
|psi> = prod_{i=0}^{p-1} [exp(+i beta_i B) exp(-i gamma_i C)] |+>^N, B = sum_j X_j;
gamma_i = (i+1)/p * dg, beta_i = (1 - i/p) * db  (Montanez-Barrera & Michielsen 2405.09169 Eq. 4).
Cost normalisation: C = (H - const) / max(max|h_i|, max|J_ij|) of the Ising form (x = (1 - z)/2).
"""
import numpy as np

P_LIST = (3, 10)
SLOPES = tuple(np.round(np.arange(0.1, 2.31, 0.1), 2))  # 23 x 23 grid


def _apply_mixer(psi, beta, n, sign=+1):
    c = np.cos(beta)[:, None]
    s = (sign * 1j * np.sin(beta))[:, None]
    G = psi.shape[0]
    for j in range(n):
        v = psi.reshape(G, 2 ** (n - 1 - j), 2, 2 ** j)
        psi = (c[:, :, None, None] * v + s[:, :, None, None] * v[:, :, ::-1, :]).reshape(G, -1)
    return psi


def qaoa_probs(cdiag, gammas, betas):
    gammas = np.atleast_2d(np.asarray(gammas, float))
    betas = np.atleast_2d(np.asarray(betas, float))
    G, p = gammas.shape
    n = int(round(np.log2(len(cdiag))))
    psi = np.full((G, 2 ** n), 2 ** (-n / 2), dtype=complex)
    for i in range(p):
        psi = psi * np.exp(-1j * gammas[:, i:i + 1] * cdiag[None, :])
        psi = _apply_mixer(psi, betas[:, i], n)
    return psi.real ** 2 + psi.imag ** 2


def lr_angles(dg, db, p):
    i = np.arange(p)
    return (i + 1) / p * dg, (1 - i / p) * db


def ising_scale(a2, b2):
    """max(|h|, |J|) of the Ising form of E(x) = a.x + sum_{i<j} b_ij x_i x_j with x = (1 - z)/2."""
    B = b2 + b2.T
    h = -a2 / 2.0 - B.sum(axis=1) / 4.0
    J = np.triu(b2, 1) / 4.0
    return float(max(np.max(np.abs(h)), np.max(np.abs(J))))


def cost_diag(a2, b2):
    n = len(a2)
    k = np.arange(2 ** n, dtype=np.int64)
    Xb = ((k[:, None] >> np.arange(n)) & 1).astype(float)
    E = Xb @ a2 + ((Xb @ b2) * Xb).sum(1)
    return (E - E.mean()) / ising_scale(a2, b2), Xb


def metrics_from_probs(P, p, Xb, Eobj):
    """P: (G, 2^n). Returns p_opt, p_feas, expected rank percentile of feasible outcomes (conditional)."""
    import common as C
    opt = np.asarray(p["opt"], dtype=np.int64)
    feas = Xb.sum(1) == p["K"]
    rp = np.zeros(len(Eobj))
    rp[feas] = C.rank_pct(p, Eobj[feas])
    popt = P[:, opt].sum(1)
    pfeas = P[:, feas].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rank = (P[:, feas] * rp[feas]).sum(1) / pfeas
    return popt, pfeas, rank


def S95(p, cap=1e9):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.minimum(cap, np.maximum(1.0, np.log(0.05) / np.log1p(-p)))


def slope_grid():
    g = np.array([(dg, db) for dg in SLOPES for db in SLOPES])
    return g[:, 0], g[:, 1]


def eval_grid(cdiag, p_layers, dgs, dbs, chunk=64):
    out = []
    for s in range(0, len(dgs), chunk):
        ga, be = zip(*(lr_angles(dg, db, p_layers) for dg, db in zip(dgs[s:s + chunk], dbs[s:s + chunk])))
        out.append(qaoa_probs(cdiag, np.array(ga), np.array(be)))
    return np.vstack(out)
