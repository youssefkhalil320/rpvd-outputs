#!/usr/bin/env python3
"""Experiment B: empirical check of Proposition 1 (collinear reward terms vanish under GRPO group normalisation).

Within a group, regress the safety reward b on the standard reward a: b = alpha + beta*a + eps (least squares).
Proposition 1 (exact identities, population std):
  corr(z_a, z_b) = sign(beta) * sqrt(R^2),   R^2 = 1 - Var(eps)/Var(b)
  mean_i (z_a,i - z_b,i)^2 = 2 * (1 - corr(z_a, z_b))
so eps = 0 gives identical advantages, and the advantage change is governed by the residual variance share
Var(eps)/Var(b). This script measures R^2, the residual share and checks both identities on the same 8B RL dev
groups (groups of 8, as in training) used by analyze_safety_reward.py.
"""
import glob
import json
import statistics
from pathlib import Path

import numpy as np

import rl_reward
from postprocess_predictions import load_lexicon
from rl_reward import image_reward

rl_reward.set_name_match("canonical")
lex = load_lexicon(Path("data/drug_lexicon_v2_train.txt"))
rows = [json.loads(l) for f in sorted(glob.glob("outputs/passk/8b_rl_dev_n128_s*.jsonl")) for l in open(f)]
out = {"groups": 0, "r2": [], "resid_share": [], "beta": [], "corr": [], "identity1_err": [], "identity2_err": [],
       "msd": [], "flip": [], "same_top": 0}
for r in rows:
    if not r["gold_medications"]:
        continue
    for g in range(4):
        texts = r["samples"][g * 8:(g + 1) * 8]
        a = np.array([image_reward(t, r["gold_medications"], lex, 0.45).total for t in texts])
        b = np.array([image_reward(t, r["gold_medications"], lex, 0.45, 0.3, 0.2).total for t in texts])
        if a.std() < 1e-6 or b.std() < 1e-6:
            continue
        out["groups"] += 1
        beta = float(np.cov(a, b, bias=True)[0, 1] / a.var())
        eps = b - b.mean() - beta * (a - a.mean())
        r2 = 1 - eps.var() / b.var()
        za, zb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
        c = float(np.mean(za * zb))
        out["r2"].append(r2); out["resid_share"].append(float(eps.var() / b.var())); out["beta"].append(beta)
        out["corr"].append(c)
        out["identity1_err"].append(abs(c - np.sign(beta) * np.sqrt(max(r2, 0))))
        msd = float(np.mean((za - zb) ** 2))
        out["msd"].append(msd); out["identity2_err"].append(abs(msd - 2 * (1 - c)))
        out["flip"].append(float(np.mean(np.sign(za) != np.sign(zb))))
        out["same_top"] += int(np.argmax(a) == np.argmax(b))
q = lambda v: {"median": float(statistics.median(v)), "mean": float(np.mean(v)), "p10": float(np.quantile(v, 0.1)),
               "p90": float(np.quantile(v, 0.9))}
summary = {"groups": out["groups"], "R2": q(out["r2"]), "residual_variance_share": q(out["resid_share"]),
           "beta": q(out["beta"]), "beta_negative_share": float(np.mean(np.array(out["beta"]) < 0)),
           "advantage_corr": q(out["corr"]), "mean_sq_adv_change": q(out["msd"]),
           "identity1_max_abs_err": float(max(out["identity1_err"])), "identity2_max_abs_err": float(max(out["identity2_err"])),
           "groups_exactly_collinear(resid<1e-9)": float(np.mean(np.array(out["resid_share"]) < 1e-9)),
           "sign_flip_rate": float(np.mean(out["flip"])), "same_best_sample": out["same_top"] / out["groups"]}
Path("outputs/novel/prop_collinear.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
