#!/usr/bin/env python3
"""Two-panel absorption figure from outputs/novel/absorption/absorption_dev.json (dev only)."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

r = json.load(open("outputs/novel/absorption/absorption_dev.json"))
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
ks = np.arange(1, 10)
corr = r["panel1_correct_main_support"]; corr_n = np.array([corr.get(str(k), 0) for k in ks], float)
new = {}
for name in ("setrl", "tta"):
    for k, v in r["variants"][name]["new_support_hist"].items():
        new[int(k)] = new.get(int(k), 0) + v
new_n = np.array([new.get(k, 0) for k in ks], float)
w = 0.38
a.bar(ks - w / 2 - 0.01, corr_n / corr_n.sum(), w, color=BLUE, label=f"all correct slots, main (n={int(corr_n.sum())})")
a.bar(ks + w / 2 + 0.01, new_n / new_n.sum(), w, color=ORANGE, label=f"new drugs, set-RL + views (n={int(new_n.sum())})")
a.set_xticks(ks); a.set_xlabel("support: readings (of 9) naming the slot"); a.set_ylabel("share of slots")
a.set_title("(a) New coverage lives at support 1–2", loc="left", fontsize=9, color=INK)
a.legend(frameon=False, fontsize=7.5, loc="upper center")
p2 = r["panel2_main_by_support"]
pc = [p2[str(k)]["p_correct"] for k in ks]; pk = [p2[str(k)]["p_kept"] for k in ks]
b.plot(ks, pc, "-o", color=BLUE, lw=2, ms=5, label="P(slot correct | k)")
b.plot(ks, pk, "-s", color=ORANGE, lw=2, ms=5, label="P(slot kept | k), out-of-fold")
b.set_xticks(ks); b.set_ylim(0, 1); b.set_xlabel("support k"); b.set_ylabel("probability")
b.annotate(f"k=1: {pc[0]*100:.0f}% correct, {pk[0]*100:.0f}% kept\n({p2['1']['slots']} slots)", (1, pc[0]), (5.3, 0.06),
           fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
b.set_title("(b) The selector tracks correctness", loc="left", fontsize=9, color=INK)
b.legend(frameon=False, fontsize=7.5, loc="upper left")
b.grid(axis="y", color="#e5e5e5", lw=0.6); b.set_axisbelow(True)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"outputs/novel/absorption/absorption_fig.{ext}", dpi=200)
print("saved")
