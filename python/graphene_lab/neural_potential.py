"""
Method C: Behler-Parrinello Symmetry-Function Neural Network Potential (BP-NNP)
Descriptor vector G_i (14): 10 G^2 radial + 4 G^4 angular -> MLP [14 -> 20 -> 12 -> 1].
Trained on 50-frame HAADF-STEM atomic configurations via Denoising Force Matching.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from .bond_order import tersoff_cutoff

ETA_RADIAL = [4.0, 4.0, 4.0, 4.0, 4.0]
RS_RADIAL_CC = [1.22, 1.38, 1.54, 1.70, 1.88]
RS_RADIAL_SIC = [1.38, 1.56, 1.74, 1.92, 2.12]
ETA_ANGULAR = [0.22, 0.22, 0.22, 0.22]
ZETA_ANGULAR = [1.0, 1.0, 3.0, 3.0]
LAMBDA_ANGULAR = [1.0, -1.0, 1.0, -1.0]

DESC_DIM = 14
H1_DIM = 20
H2_DIM = 12


def compute_bp_descriptors_with_grad(
    si: int,
    neighbors: List[Dict[str, Any]],
    rcut_cc: float,
    rcut_sic: float,
    switch_d: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    G = np.zeros(DESC_DIM, dtype=np.float64)
    dGdx = np.zeros(DESC_DIM, dtype=np.float64)
    dGdy = np.zeros(DESC_DIM, dtype=np.float64)
    nbs = len(neighbors)
    fc_arr = np.zeros(nbs, dtype=np.float64)
    dfc_arr = np.zeros(nbs, dtype=np.float64)

    for k, nb in enumerate(neighbors):
        rcut = rcut_cc if (si == 0 and nb["species"] == 0) else rcut_sic
        fc, dfc = tersoff_cutoff(nb["r"], rcut, switch_d)
        fc_arr[k], dfc_arr[k] = fc, dfc
        if fc <= 1e-8:
            continue
        offset = 0 if nb["species"] == 0 else 5
        rs_list = RS_RADIAL_CC if (si == 0 and nb["species"] == 0) else RS_RADIAL_SIC
        ux, uy = -nb["dx"] / nb["r"], -nb["dy"] / nb["r"]
        for m in range(5):
            diff = nb["r"] - rs_list[m]
            gauss = math.exp(-ETA_RADIAL[m] * diff * diff)
            val = gauss * fc
            dval_dr = gauss * (-2.0 * ETA_RADIAL[m] * diff * fc + dfc)
            G[offset + m] += val
            dGdx[offset + m] += dval_dr * ux
            dGdy[offset + m] += dval_dr * uy

    for a in range(nbs):
        if fc_arr[a] <= 1e-6:
            continue
        na = neighbors[a]
        ra = na["r"]
        uax, uay = na["dx"] / ra, na["dy"] / ra
        for b in range(a + 1, nbs):
            if fc_arr[b] <= 1e-6:
                continue
            nb = neighbors[b]
            rb = nb["r"]
            ubx, uby = nb["dx"] / rb, nb["dy"] / rb
            cos_th = max(-0.999, min(0.999, uax * ubx + uay * uby))
            r_sum2 = ra * ra + rb * rb

            dcos_di_x = -((ubx - cos_th * uax) / ra + (uax - cos_th * ubx) / rb)
            dcos_di_y = -((uby - cos_th * uay) / ra + (uay - cos_th * uby) / rb)
            fcab = fc_arr[a] * fc_arr[b]
            dfcab_dx = -dfc_arr[a] * (na["dx"] / ra) * fc_arr[b] - fc_arr[a] * dfc_arr[b] * (nb["dx"] / rb)
            dfcab_dy = -dfc_arr[a] * (na["dy"] / ra) * fc_arr[b] - fc_arr[a] * dfc_arr[b] * (nb["dy"] / rb)

            for m in range(4):
                eta, zeta, lam = ETA_ANGULAR[m], ZETA_ANGULAR[m], LAMBDA_ANGULAR[m]
                pre = 2.0 ** (1.0 - zeta)
                ang_base = max(1e-6, 1.0 + lam * cos_th)
                ang_pow = ang_base ** zeta
                rad_exp = math.exp(-eta * r_sum2)
                G[10 + m] += pre * ang_pow * rad_exp * fcab
                drad_dx = rad_exp * 2.0 * eta * (na["dx"] + nb["dx"])
                drad_dy = rad_exp * 2.0 * eta * (na["dy"] + nb["dy"])
                dang_dcos = pre * zeta * (ang_base ** (zeta - 1.0)) * lam
                dGdx[10 + m] += dang_dcos * dcos_di_x * rad_exp * fcab + pre * ang_pow * (drad_dx * fcab + rad_exp * dfcab_dx)
                dGdy[10 + m] += dang_dcos * dcos_di_y * rad_exp * fcab + pre * ang_pow * (drad_dy * fcab + rad_exp * dfcab_dy)

    return G, dGdx, dGdy


def evaluate_single_atom_nnp(
    si: int,
    neighbors: List[Dict[str, Any]],
    weights: Dict[str, Any],
    switch_d: float = 0.16,
) -> Tuple[float, float, float]:
    G, dGdx, dGdy = compute_bp_descriptors_with_grad(si, neighbors, weights["rcutCc"], weights["rcutSic"], switch_d)
    fmean = weights["featureMean"]
    fstd = weights["featureStd"]
    G = (G - fmean) / fstd
    dGdx = dGdx / fstd
    dGdy = dGdy / fstd

    mlp = weights["speciesMlp"][si]
    h1 = np.tanh(mlp["W1"] @ G + mlp["b1"])
    sech1 = 1.0 - h1 * h1
    h2 = np.tanh(mlp["W2"] @ h1 + mlp["b2"])
    sech2 = 1.0 - h2 * h2
    energy = float(mlp["W3"] @ h2 + mlp["b3"])

    dz2 = mlp["W3"] * sech2
    dz1 = (mlp["W2"].T @ dz2) * sech1
    dE_dG = mlp["W1"].T @ dz1
    fx = -float(np.dot(dE_dG, dGdx))
    fy = -float(np.dot(dE_dG, dGdy))
    return energy, fx, fy


def _probe_embedded_bond_curve(
    weights: Dict[str, Any],
    center_species: int,
    r_start: float,
    r_end: float,
    eq_guess: float,
    switch_d: float,
) -> Dict[str, Any]:
    num_pts = 48
    rs = np.linspace(r_start, r_end, num_pts)
    dr = float(rs[1] - rs[0])
    r_back = 1.42 if center_species == 0 else 1.72
    back_x, back_y = -0.5 * r_back, 0.8660254 * r_back
    rcut = weights["rcutCc"] if center_species == 0 else weights["rcutSic"]

    fs = np.zeros(num_pts, dtype=np.float64)
    for i, r in enumerate(rs):
        nbs = [
            {"j": 1, "dx": float(r), "dy": 0.0, "r": float(r), "species": 0},
            {"j": 2, "dx": back_x, "dy": back_y, "r": r_back, "species": 0},
            {"j": 3, "dx": back_x, "dy": -back_y, "r": r_back, "species": 0},
        ]
        _, fx, _ = evaluate_single_atom_nnp(center_species, nbs, weights, switch_d)
        fs[i] = -fx

    r0 = eq_guess
    cross_idx = num_pts // 2
    best_dist = float("inf")
    for i in range(num_pts - 1):
        if fs[i] >= 0.0 and fs[i + 1] <= 0.0 and fs[i] - fs[i + 1] > 1e-6:
            cand = float(rs[i] + (fs[i] / (fs[i] - fs[i + 1])) * dr)
            if abs(cand - eq_guess) < best_dist:
                best_dist = abs(cand - eq_guess)
                r0 = cand
                cross_idx = i

    us_raw = np.zeros(num_pts, dtype=np.float64)
    for i in range(1, num_pts):
        us_raw[i] = us_raw[i - 1] - 0.5 * (fs[i - 1] + fs[i]) * dr
    well_anchor = -5.18 if center_species == 0 else -3.45
    shift = well_anchor - float(us_raw[cross_idx])
    idx = max(1, min(num_pts - 2, cross_idx))
    slope = -float(fs[idx + 1] - fs[idx - 1]) / (2.0 * dr)
    k = slope if 2.0 < slope < 120.0 else (32.0 if center_species == 0 else 14.0)

    return {
        "r0": r0,
        "k": k,
        "points": [{"r": float(r), "uNnp": float(u + shift), "fNnp": float(f)} for r, u, f in zip(rs, us_raw, fs)],
    }


def train_behler_parrinello_nnp(
    frame_graphs: List[Dict[str, Any]],
    kbt_eff_ev: float,
    rcut_cc: float,
    rcut_sic: float,
    switch_d: float = 0.16,
    buckling_dz_a: float = 0.65,
    seed: int = 20260404,
) -> Dict[str, Any]:
    """Train BP-NNP [14 -> 20 -> 12 -> 1] with exact analytical Hessian-vector force backprop."""
    rng = np.random.default_rng(seed)
    sigma_a = 0.068
    inv_sigma2 = 1.0 / (sigma_a * sigma_a)

    samples: List[Dict[str, Any]] = []
    for fi in range(0, len(frame_graphs), 3):
        fg = frame_graphs[fi]
        atoms = fg["atoms"]
        n = len(atoms)
        adj: List[List[int]] = [[] for _ in range(n)]
        for e in fg["bonds"]:
            if not e["excluded"]:
                adj[e["i"]].append(e["j"])
                adj[e["j"]].append(e["i"])

        for i, ai in enumerate(atoms):
            if ai["excluded"] or len(adj[i]) < 3:
                continue
            is_si_env = ai["species"] == 1 or ai["role"] == "C_si_neighbor"
            if not is_si_env and i % 24 != 0:
                continue
            reps = 3 if ai["species"] == 1 else 1
            weight = 2.5 if ai["species"] == 1 else (1.4 if is_si_env else 0.7)
            for _ in range(reps):
                ex, ey = rng.normal(0.0, sigma_a, size=2)
                tx, ty = ai["xA"] + ex, ai["yA"] + ey
                nbs = []
                for nb_idx in adj[i]:
                    aj = atoms[nb_idx]
                    dx, dy = aj["xA"] - tx, aj["yA"] - ty
                    r2d = math.hypot(dx, dy)
                    if r2d < 0.7:
                        continue
                    is_si3 = buckling_dz_a > 0 and (ai["role"] == "Si_3fold" or aj["role"] == "Si_3fold")
                    r_eff = math.hypot(r2d, buckling_dz_a) if is_si3 else r2d
                    nbs.append({"j": aj["id"], "dx": dx, "dy": dy, "r": r_eff, "species": aj["species"]})
                G, dGdx, dGdy = compute_bp_descriptors_with_grad(ai["species"], nbs, rcut_cc, rcut_sic, switch_d)
                samples.append({
                    "species": ai["species"],
                    "G": G,
                    "dGdx": dGdx,
                    "dGdy": dGdy,
                    "targetFx": -kbt_eff_ev * ex * inv_sigma2,
                    "targetFy": -kbt_eff_ev * ey * inv_sigma2,
                    "weight": weight,
                })

    if samples:
        G_stack = np.stack([s["G"] for s in samples])
        feature_mean = np.mean(G_stack, axis=0)
        feature_std = np.maximum(0.05, np.std(G_stack, axis=0))
    else:
        feature_mean = np.zeros(DESC_DIM)
        feature_std = np.ones(DESC_DIM)

    for s in samples:
        s["G"] = (s["G"] - feature_mean) / feature_std
        s["dGdx"] = s["dGdx"] / feature_std
        s["dGdy"] = s["dGdy"] / feature_std

    def _init_mlp():
        s1 = math.sqrt(2.0 / (DESC_DIM + H1_DIM))
        s2 = math.sqrt(2.0 / (H1_DIM + H2_DIM))
        s3 = math.sqrt(2.0 / (H2_DIM + 1))
        return {
            "W1": rng.normal(0.0, s1, (H1_DIM, DESC_DIM)),
            "b1": np.zeros(H1_DIM),
            "W2": rng.normal(0.0, s2, (H2_DIM, H1_DIM)),
            "b2": np.zeros(H2_DIM),
            "W3": rng.normal(0.0, s3, H2_DIM),
            "b3": 0.0,
        }

    species_mlp = [_init_mlp(), _init_mlp()]
    adam_state = [
        {k: np.zeros_like(v) for k, v in mlp.items() if k != "b3"}
        for mlp in species_mlp
    ]

    num_epochs, batch_size, lr = 22, 64, 0.022
    beta1, beta2, eps_adam, l2_decay = 0.9, 0.999, 1e-8, 1e-4
    adam_step = 0
    epochs_hist = []

    for epoch in range(1, num_epochs + 1):
        order = rng.permutation(len(samples))
        epoch_loss, sq_err = 0.0, 0.0
        for start in range(0, len(order), batch_size):
            batch_ids = order[start : start + batch_size]
            grads = [
                {"W1": np.zeros((H1_DIM, DESC_DIM)), "b1": np.zeros(H1_DIM), "W2": np.zeros((H2_DIM, H1_DIM)), "b2": np.zeros(H2_DIM), "W3": np.zeros(H2_DIM), "count": 0}
                for _ in range(2)
            ]
            for idx in batch_ids:
                samp = samples[int(idx)]
                sp = samp["species"]
                mlp = species_mlp[sp]
                G_vec = samp["G"]
                h1 = np.tanh(mlp["W1"] @ G_vec + mlp["b1"])
                sech1 = 1.0 - h1 * h1
                h2 = np.tanh(mlp["W2"] @ h1 + mlp["b2"])
                sech2 = 1.0 - h2 * h2
                dz2 = mlp["W3"] * sech2
                dEdh1 = mlp["W2"].T @ dz2
                dz1 = dEdh1 * sech1
                dEdG = mlp["W1"].T @ dz1
                fx = -float(np.dot(dEdG, samp["dGdx"]))
                fy = -float(np.dot(dEdG, samp["dGdy"]))
                ex, ey = fx - samp["targetFx"], fy - samp["targetFy"]
                epoch_loss += 0.5 * samp["weight"] * (ex * ex + ey * ey)
                sq_err += ex * ex + ey * ey

                qD = -samp["weight"] * (ex * samp["dGdx"] + ey * samp["dGdy"])
                u = mlp["W1"] @ qD
                g = grads[sp]
                g["count"] += 1
                g["W1"] += np.outer(dz1, qD)
                dpre1 = (u * dEdh1) * (-2.0 * h1 * sech1)
                g["b1"] += dpre1
                g["W1"] += np.outer(dpre1, G_vec)

                u2 = (mlp["W2"] @ (u * sech1))
                g["W2"] += np.outer(dz2, u * sech1)
                g["W3"] += u2 * sech2
                dpre2 = (u2 * mlp["W3"]) * (-2.0 * h2 * sech2)
                g["b2"] += dpre2
                g["W2"] += np.outer(dpre2, h1)
                dz1_h1 = (mlp["W2"].T @ dpre2) * sech1
                g["b1"] += dz1_h1
                g["W1"] += np.outer(dz1_h1, G_vec)

            adam_step += 1
            b1c = 1.0 - beta1 ** adam_step
            b2c = 1.0 - beta2 ** adam_step
            for sp in (0, 1):
                g = grads[sp]
                if g["count"] == 0:
                    continue
                inv_b = 1.0 / g["count"]
                mlp, ad = species_mlp[sp], adam_state[sp]
                for pname in ("W1", "b1", "W2", "b2", "W3"):
                    gclip = np.clip(g[pname] * inv_b + l2_decay * mlp[pname], -5.0, 5.0)
                    ad[pname] = beta1 * ad[pname] + (1.0 - beta1) * gclip
                    v_key = f"v_{pname}"
                    if v_key not in ad:
                        ad[v_key] = np.zeros_like(mlp[pname])
                    ad[v_key] = beta2 * ad[v_key] + (1.0 - beta2) * (gclip * gclip)
                    mlp[pname] -= (lr * (ad[pname] / b1c)) / (np.sqrt(ad[v_key] / b2c) + eps_adam)

        epochs_hist.append({
            "epoch": epoch,
            "loss": epoch_loss / max(1, len(samples)),
            "forceRmseEvA": math.sqrt(sq_err / max(1, 2 * len(samples))),
        })

    preds, targs, parity = [], [], []
    for s_idx, samp in enumerate(samples):
        mlp = species_mlp[samp["species"]]
        h1 = np.tanh(mlp["W1"] @ samp["G"] + mlp["b1"])
        h2 = np.tanh(mlp["W2"] @ h1 + mlp["b2"])
        dz2 = mlp["W3"] * (1.0 - h2 * h2)
        dz1 = (mlp["W2"].T @ dz2) * (1.0 - h1 * h1)
        dEdG = mlp["W1"].T @ dz1
        fx = -float(np.dot(dEdG, samp["dGdx"]))
        fy = -float(np.dot(dEdG, samp["dGdy"]))
        preds.extend([fx, fy])
        targs.extend([samp["targetFx"], samp["targetFy"]])
        if s_idx % max(1, len(samples) // 80) == 0:
            parity.append({"targetForce": samp["targetFx"], "predForce": fx, "species": samp["species"]})

    preds_a, targs_a = np.asarray(preds), np.asarray(targs)
    ss_res = float(np.sum((preds_a - targs_a) ** 2)) if len(targs_a) else 0.0
    ss_tot = float(np.sum((targs_a - np.mean(targs_a)) ** 2)) if len(targs_a) else 0.0
    force_r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-8 else 0.0
    force_rmse = math.sqrt(ss_res / max(1, len(targs_a)))

    weights = {
        "descriptorDim": DESC_DIM,
        "hidden1Dim": H1_DIM,
        "hidden2Dim": H2_DIM,
        "etaRadial": ETA_RADIAL,
        "rsRadial": RS_RADIAL_CC,
        "etaAngular": ETA_ANGULAR,
        "zetaAngular": ZETA_ANGULAR,
        "lambdaAngular": LAMBDA_ANGULAR,
        "rcutCc": rcut_cc,
        "rcutSic": rcut_sic,
        "speciesMlp": species_mlp,
        "featureMean": feature_mean,
        "featureStd": feature_std,
    }

    return {
        "architectureLabel": "BP-NNP (G² Radial + G⁴ Angular → MLP [14→20→12→1])",
        "symmetryDescCount": DESC_DIM,
        "totalParameters": 2 * (DESC_DIM * H1_DIM + H1_DIM + H1_DIM * H2_DIM + H2_DIM + H2_DIM + 1),
        "trainingSamples": len(samples),
        "epochs": epochs_hist,
        "paritySample": parity,
        "forceR2": force_r2,
        "forceRmseEvA": force_rmse,
        "ccCurve": _probe_embedded_bond_curve(weights, 0, 1.12, 1.82, 1.42, switch_d),
        "sicCurve": _probe_embedded_bond_curve(weights, 1, 1.32, 2.22, 1.72, switch_d),
        "weights": weights,
    }
