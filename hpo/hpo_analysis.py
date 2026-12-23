#!/usr/bin/env python3
"""
hpo_analysis.py  -  compare all trials of an hpo_setup.py experiment.

    python hpo_analysis.py --root hpo_glpg_20261222_all_n32 [--top-k 5] [--n-jobs 4]

Outputs go to <root>/analysis/ :
    trial_metrics.csv, config_summary.csv, best_config.json, summary.txt, index.html
    figures/*.png
    cache/*.csv.gz         per-molecule properties (re-used on re-runs)

How trials are judged
---------------------
Each trial's RL scoring function differs (property windows, weights, ...), so the
RL training score is NOT comparable between trials. Instead the FINAL RL model of
every trial is sampled (Eval/sample_rl.csv, written by run_trial.sh) and judged by
ONE common yardstick, defined in CRITERIA below:

    pass      = molecule meets all CRITERIA (drug-likeness, no alerts, QED, SA)
    novel     = not (canonically) identical to a known GlpG inhibitor
    objective = number of distinct Bemis-Murcko scaffolds among unique, novel,
                passing molecules, per 1000 sampled      (--objective to change)

i.e. it rewards models that make many acceptable *and* structurally varied
molecules, not just one good scaffold repeated.

Requirements (login node, inside ~/reinvent4):  pip install scikit-learn seaborn tensorboard
"""

import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# Yardstick (edit to taste). Applied identically to every trial.
# ══════════════════════════════════════════════════════════════════════════════
CRITERIA = dict(
    mw=(200.0, 500.0), logp=(-0.5, 5.0), tpsa_max=140.0,
    hbd_max=5, hba_max=10, rotb_max=10,
    qed_min=0.5, sa_max=4.5,          # sa_max ignored if no SA scorer is available
    no_alerts=True,
)
NOVELTY_COVERAGE_SIM = 0.4            # a known inhibitor is "covered" if a generated molecule is this similar
ALERT_SMARTS = [                      # same list as Gen.py CUSTOM_ALERT_SMARTS
    "[*;r{8-17}]", "[#8][#8]", "[#6;+]", "[#16][#16]", "[#7;!n][S;!$(S(=O)=O)]",
    "[#7;!n][#7;!n]", "C#C", "C(=[O,S])[O,S]",
    "[#7;!n][C;!$(C(=[O,N])[N,O])][#16;!s]", "[#7;!n][C;!$(C(=[O,N])[N,O])][#7;!n]",
    "[#7;!n][C;!$(C(=[O,N])[N,O])][#8;!o]", "[#8;!o][C;!$(C(=[O,N])[N,O])][#16;!s]",
    "[#8;!o][C;!$(C(=[O,N])[N,O])][#8;!o]", "[#16;!s][C;!$(C(=[O,N])[N,O])][#16;!s]",
]
_ALERTS = [Chem.MolFromSmarts(s) for s in ALERT_SMARTS]
_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _load_sascorer():
    try:                                              # bundled with REINVENT4
        from reinvent_plugins.components.SAScore.sascorer import calculateScore
        return calculateScore
    except Exception:
        pass
    try:                                              # RDKit Contrib
        from rdkit.Chem import RDConfig
        sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
        import sascorer
        return sascorer.calculateScore
    except Exception:
        return None


SA = _load_sascorer()

# ══════════════════════════════════════════════════════════════════════════════
# Chemistry helpers
# ══════════════════════════════════════════════════════════════════════════════

def canon(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return (Chem.MolToSmiles(m, isomericSmiles=False), m) if m is not None else (None, None)


def mol_props(m):
    d = dict(
        mw=Descriptors.MolWt(m), logp=rdMolDescriptors.CalcCrippenDescriptors(m)[0],
        tpsa=rdMolDescriptors.CalcTPSA(m), hbd=rdMolDescriptors.CalcNumHBD(m),
        hba=rdMolDescriptors.CalcNumHBA(m), rotb=rdMolDescriptors.CalcNumRotatableBonds(m),
        arom=rdMolDescriptors.CalcNumAromaticRings(m), qed=QED.qed(m),
        sa=SA(m) if SA else np.nan,
        alerts=any(m.HasSubstructMatch(p) for p in _ALERTS if p is not None),
    )
    try:
        d["scaffold"] = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception:
        d["scaffold"] = ""
    return d


def passes(p):
    c = CRITERIA
    ok = (c["mw"][0] <= p["mw"] <= c["mw"][1] and c["logp"][0] <= p["logp"] <= c["logp"][1]
          and p["tpsa"] <= c["tpsa_max"] and p["hbd"] <= c["hbd_max"] and p["hba"] <= c["hba_max"]
          and p["rotb"] <= c["rotb_max"] and p["qed"] >= c["qed_min"])
    if SA is not None and not np.isnan(p["sa"]):
        ok = ok and p["sa"] <= c["sa_max"]
    if c["no_alerts"]:
        ok = ok and not p["alerts"]
    return bool(ok)


def fp_objs(mols):
    return [_FPGEN.GetFingerprint(m) for m in mols]


def fp_numpy(mols):
    return np.array([_FPGEN.GetFingerprintAsNumPy(m) for m in mols], dtype=np.uint8)


def internal_diversity(fps, n_max=1000, seed=0):
    if len(fps) < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    if len(fps) > n_max:
        fps = [fps[i] for i in rng.choice(len(fps), n_max, replace=False)]
    sims = [DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]) for i in range(len(fps) - 1)]
    return 1.0 - float(np.mean(np.concatenate(sims)))


def read_smiles_column(path):
    df = pd.read_csv(path)
    if "SMILES" not in df.columns:
        cols = [c for c in df.columns if c.lower().strip() == "smiles"]
        if not cols:
            df = pd.read_csv(path, sep=None, engine="python")
            cols = [c for c in df.columns if c.lower().strip() == "smiles"]
        if not cols:
            raise ValueError(f"no SMILES column in {path}: {list(df.columns)}")
        df = df.rename(columns={cols[0]: "SMILES"})
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Per-trial evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_sample(csv_path, ref, cache_path, recompute=False):
    """Judge one sampled CSV with the common yardstick. Returns (metrics, per-molecule df)."""
    ref_canon, ref_fps = ref["canon"], ref["fps"]
    if cache_path.exists() and not recompute:
        mol_df = pd.read_csv(cache_path)
        meta = json.loads(Path(str(cache_path) + ".meta").read_text())
        n_sampled, n_valid = meta["n_sampled"], meta["n_valid"]
    else:
        raw = read_smiles_column(csv_path)
        n_sampled = len(raw)
        recs = []
        seen = {}
        n_valid = 0
        for smi in raw["SMILES"]:
            c, m = canon(smi)
            if c is None:
                continue
            n_valid += 1
            if c in seen:
                continue
            seen[c] = 1
            p = mol_props(m)
            p["smiles"] = c
            p["passes"] = passes(p)
            fp = _FPGEN.GetFingerprint(m)
            p["max_sim_ref"] = max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))
            p["novel"] = c not in ref_canon
            recs.append(p)
        mol_df = pd.DataFrame(recs)
        mol_df.to_csv(cache_path, index=False)
        Path(str(cache_path) + ".meta").write_text(json.dumps({"n_sampled": n_sampled, "n_valid": n_valid}))

    if mol_df.empty:
        return dict(n_sampled=n_sampled, n_valid=n_valid), mol_df

    good = mol_df[mol_df["passes"] & mol_df["novel"]]
    n_scaf = good["scaffold"].replace("", np.nan).dropna().nunique()
    all_fps = fp_objs([Chem.MolFromSmiles(s) for s in mol_df["smiles"]])
    good_fps = fp_objs([Chem.MolFromSmiles(s) for s in good["smiles"]]) if len(good) else []
    # coverage of the known inhibitors by the generated set
    cov = np.mean([max(DataStructs.BulkTanimotoSimilarity(r, all_fps)) >= NOVELTY_COVERAGE_SIM
                   for r in ref_fps])
    per1000 = 1000.0 / max(n_sampled, 1)
    m = dict(
        n_sampled=n_sampled, n_valid=n_valid, n_unique=len(mol_df),
        valid_frac=n_valid / max(n_sampled, 1),
        unique_frac=len(mol_df) / max(n_valid, 1),
        novel_frac=float(mol_df["novel"].mean()),
        pass_frac=float(mol_df["passes"].mean()),
        n_good=len(good), good_per1000=len(good) * per1000,
        n_good_scaffolds=int(n_scaf), scaffold_yield_per1000=n_scaf * per1000,
        div_all=internal_diversity(all_fps), div_good=internal_diversity(good_fps),
        ref_coverage=float(cov), mean_max_sim_ref=float(mol_df["max_sim_ref"].mean()),
        good_mean_max_sim_ref=float(good["max_sim_ref"].mean()) if len(good) else np.nan,
        **{f"mean_{k}": float(mol_df[k].mean()) for k in ("mw", "logp", "tpsa", "qed", "sa")},
    )
    return m, mol_df


def read_tl_tensorboard(trial_dir: Path):
    """Return DataFrame(epoch, train, val, valid_frac, int_div) from the TL tensorboard logs."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None
    tb_root = trial_dir / "Stage_2_TL" / "tb_TL"
    if not tb_root.exists():
        return None
    series = {}
    for d in {p.parent for p in tb_root.rglob("events.out.tfevents*")}:
        try:
            ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
            ea.Reload()
        except Exception:
            continue
        for tag in ea.Tags().get("scalars", []):
            key = f"{d.relative_to(tb_root)}|{tag}".lower()
            name = ("val" if "validation" in key else "train" if "training" in key
                    else "valid_frac" if "valid smiles" in key
                    else "int_div" if "internal diversity" in key else None)
            if name:
                ev = ea.Scalars(tag)
                series[name] = pd.Series([e.value for e in ev], index=[e.step for e in ev])
    if not series:
        return None
    df = pd.DataFrame(series)
    df.index.name = "epoch"
    return df.reset_index()


def read_rl_csvs(trial_dir: Path):
    """Per-step summary across curriculum stages: DataFrame(stage, step, gstep, score, valid_frac, dup_frac)."""
    files = sorted((trial_dir / "Stage_3_RLgen").glob("RL_gen_*.csv"),
                   key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else 0)
    rows, offset = [], 0
    for f in files:
        stage = int(f.stem.split("_")[-1])
        try:
            df = pd.read_csv(f, usecols=lambda c: c in ("Score", "SMILES_state", "step"))
        except Exception:
            continue
        if "step" not in df or df.empty:
            continue
        g = df.groupby("step").agg(score=("Score", "mean"),
                                   valid_frac=("SMILES_state", lambda s: np.mean(s.isin([1, 2]))),
                                   dup_frac=("SMILES_state", lambda s: np.mean(s == 2)))
        g = g.reset_index()
        g["stage"] = stage
        g["gstep"] = g["step"] + offset
        offset = g["gstep"].max()
        rows.append(g)
    return pd.concat(rows, ignore_index=True) if rows else None


def evaluate_trial(args):
    trial, root, ref_smiles, recompute = args
    root, tdir = Path(root), Path(root) / "trials" / trial["trial_id"]
    ref = make_ref(ref_smiles)
    cache = root / "analysis" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    out = dict(trial_id=trial["trial_id"], status="missing")
    sj = tdir / "status.json"
    if sj.exists():
        out.update({f"run_{k}": v for k, v in json.loads(sj.read_text()).items()})
        out["status"] = out.pop("run_status", "unknown")
    for tag in ("rl", "tl"):
        csv = tdir / "Eval" / f"sample_{tag}.csv"
        if csv.exists():
            try:
                m, _ = evaluate_sample(csv, ref, cache / f"{trial['trial_id']}_{tag}.csv", recompute)
                out.update({f"{tag}_{k}": v for k, v in m.items()})
            except Exception as e:                       # keep going on a bad trial
                out[f"{tag}_error"] = str(e)
    tl = read_tl_tensorboard(tdir)
    if tl is not None and "val" in tl:
        v = tl.dropna(subset=["val"])
        if len(v):
            i = v["val"].idxmin()
            out.update(tl_best_val=float(v.loc[i, "val"]), tl_best_epoch=int(v.loc[i, "epoch"]),
                       tl_final_val=float(v["val"].iloc[-1]),
                       tl_overfit_gap=float(v["val"].iloc[-1] - v["val"].min()))
        if "valid_frac" in tl:
            out["tl_valid_frac_last"] = float(tl["valid_frac"].dropna().iloc[-1])
        tl.to_csv(cache / f"{trial['trial_id']}_tl_curve.csv", index=False)
    rl = read_rl_csvs(tdir)
    if rl is not None:
        steps = rl.groupby("stage")["step"].max()
        out["rl_stages_completed"] = int(steps.size)
        out["rl_total_steps"] = int(rl["gstep"].max())
        out["rl_steps_per_stage"] = json.dumps({int(k): int(v) for k, v in steps.items()})
        last = rl[rl["stage"] == rl["stage"].max()]
        out["rl_last_stage_score"] = float(last["score"].tail(max(10, len(last) // 10)).mean())
        out["rl_valid_frac_train"] = float(rl["valid_frac"].mean())
        rl.to_csv(cache / f"{trial['trial_id']}_rl_curve.csv", index=False)
    return out


_REF = {}


def make_ref(ref_smiles):
    key = (len(ref_smiles), ref_smiles[0] if ref_smiles else "")
    if key not in _REF:
        canons, mols = [], []
        for s in ref_smiles:
            c, m = canon(s)
            if c:
                canons.append(c)
                mols.append(m)
        _REF[key] = dict(canon=set(canons), smiles=canons, mols=mols, fps=fp_objs(mols))
    return _REF[key]


# ══════════════════════════════════════════════════════════════════════════════
# Plot helpers
# ══════════════════════════════════════════════════════════════════════════════
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", path)


def hp_columns(trials, space):
    """Hyperparameters that actually vary in this experiment."""
    cols = [p["name"] for p in space] if space else []
    return [c for c in cols if c in trials.columns and trials[c].nunique() > 1]


def fig_leaderboard(cfg, objective, base, path, top_n=25):
    d = cfg.sort_values(objective, ascending=False).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.5))
    colors = ["#d62728" if b else "#4c72b0" for b in d["is_baseline"]]
    ax.barh(d["config_id"], d[objective], xerr=d.get(objective + "_sd"), color=colors, capsize=2)
    if base is not None and len(base) > 0:
        mu, sd = base.mean(), base.std(ddof=0) if len(base) > 1 else 0
        ax.axvline(mu, color="#d62728", ls="--", lw=1)
        if sd > 0:
            ax.axvspan(mu - sd, mu + sd, color="#d62728", alpha=0.12, label="baseline ± 1 SD (seed noise)")
            ax.legend(frameon=False, loc="lower right")
    ax.set_xlabel(f"{objective}  (distinct scaffolds of unique, novel, passing molecules / 1000 sampled)")
    ax.set_title("Configuration leaderboard (red = baseline)")
    savefig(fig, path)


def fig_effects(cfg, hps, objective, base_mu, path):
    n = len(hps)
    if n == 0:
        return
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.9 * nrow), squeeze=False)
    d = cfg[~cfg["is_baseline"]]
    for ax, hp in zip(axes.ravel(), hps):
        x = d[hp]
        numeric = pd.api.types.is_numeric_dtype(x) and x.nunique() > 6 and x.dtype != bool
        if numeric:
            ax.scatter(x, d[objective], s=22, alpha=0.8, color="#4c72b0")
            if (x > 0).all() and x.max() / x.min() > 20:
                ax.set_xscale("log")
            # rolling-median trend
            o = np.argsort(x.values)
            if len(o) >= 8:
                k = max(3, len(o) // 5)
                y = pd.Series(d[objective].values[o]).rolling(k, center=True, min_periods=2).median()
                ax.plot(x.values[o], y, color="#c44e52", lw=1.5)
        else:
            cats = sorted(x.astype(str).unique(), key=lambda s: (len(s), s))
            data = [d.loc[x.astype(str) == c, objective].dropna().values for c in cats]
            ax.boxplot(data, showfliers=False)
            ax.set_xticks(range(1, len(cats) + 1))
            ax.set_xticklabels(cats)
            for i, vals in enumerate(data, start=1):
                ax.scatter(np.random.default_rng(0).normal(i, 0.05, len(vals)), vals, s=14, alpha=0.7, color="#4c72b0")
        if base_mu is not None:
            ax.axhline(base_mu, color="#d62728", ls="--", lw=1)
        ax.set_xlabel(hp)
        ax.set_ylabel(objective if ax in axes[:, 0] else "")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Hyperparameter effects (red dashed = baseline)", y=1.0)
    savefig(fig, path)


def encode(df, cols):
    X = pd.DataFrame(index=df.index)
    for c in cols:
        s = df[c]
        if s.dtype == bool:
            X[c] = s.astype(int)
        elif pd.api.types.is_numeric_dtype(s):
            X[c] = np.log10(s) if (s > 0).all() and s.max() / max(s.min(), 1e-300) > 20 else s
        else:
            X[c] = s.astype("category").cat.codes
    return X


def fig_importance(cfg, hps, objective, path):
    d = cfg[~cfg["is_baseline"]].dropna(subset=[objective])
    if len(d) < 8 or not hps:
        print("  (too few configs for importance analysis)")
        return None
    X, y = encode(d, hps), d[objective]
    rho = X.apply(lambda c: abs(c.corr(y, method="spearman"))).fillna(0)
    imp = None
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.inspection import permutation_importance
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=0, oob_score=True).fit(X, y)
        imp = pd.Series(permutation_importance(rf, X, y, n_repeats=30, random_state=0).importances_mean, index=hps)
        oob = rf.oob_score_
    except Exception as e:
        print("  random forest unavailable:", e)
    fig, axes = plt.subplots(1, 2 if imp is not None else 1, figsize=(11 if imp is not None else 6, 0.3 * len(hps) + 2),
                             squeeze=False)
    rho.sort_values().plot.barh(ax=axes[0, 0], color="#4c72b0")
    axes[0, 0].set_title("|Spearman ρ| with objective")
    if imp is not None:
        imp.sort_values().plot.barh(ax=axes[0, 1], color="#55a868")
        axes[0, 1].set_title(f"Random-forest permutation importance\n(OOB R² = {oob:.2f}; <0.2 = treat as indicative only)")
    savefig(fig, path)
    return (imp if imp is not None else rho).sort_values(ascending=False)


def pareto_mask(x, y):
    m = np.ones(len(x), bool)
    for i in range(len(x)):
        m[i] = not np.any((x >= x[i]) & (y >= y[i]) & ((x > x[i]) | (y > y[i])))
    return m


def fig_pareto(cfg, objective, path):
    xcol, ycol = "rl_good_per1000", "rl_div_good"
    d = cfg.dropna(subset=[xcol, ycol])
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sc = ax.scatter(d[xcol], d[ycol], c=d[objective], cmap="viridis", s=45, edgecolor="k", lw=0.4)
    pm = pareto_mask(d[xcol].values, d[ycol].values)
    pf = d[pm].sort_values(xcol)
    ax.step(pf[xcol], pf[ycol], where="post", color="k", lw=1, ls=":")
    for _, r in d.sort_values(objective, ascending=False).head(6).iterrows():
        ax.annotate(r["config_id"], (r[xcol], r[ycol]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    b = d[d["is_baseline"]]
    ax.scatter(b[xcol], b[ycol], marker="*", s=220, color="#d62728", edgecolor="k", label="baseline", zorder=5)
    fig.colorbar(sc, label=objective)
    ax.set_xlabel("acceptable novel molecules per 1000 sampled (yield)")
    ax.set_ylabel("internal diversity of acceptable molecules")
    ax.set_title("Yield vs diversity (dotted = Pareto front)")
    ax.legend(frameon=False)
    savefig(fig, path)


def fig_tl_curves(trials, root, path):
    cdir = root / "analysis" / "cache"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    lrs = trials["tl_lr"].astype(float)
    norm = matplotlib.colors.LogNorm(lrs.min(), lrs.max()) if lrs.nunique() > 1 else None
    cmap = plt.cm.viridis
    drew = False
    for _, t in trials.iterrows():
        f = cdir / f"{t['trial_id']}_tl_curve.csv"
        if not f.exists():
            continue
        c = pd.read_csv(f)
        if "val" not in c:
            continue
        drew = True
        col = "k" if t["is_baseline"] else (cmap(norm(t["tl_lr"])) if norm else "#4c72b0")
        axes[0].plot(c["epoch"], c["val"], color=col, lw=2.2 if t["is_baseline"] else 1, alpha=0.9 if t["is_baseline"] else 0.6)
    if not drew:
        plt.close(fig)
        print("  (no TL tensorboard data; skipping TL curves)")
        return
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("validation NLL")
    axes[0].set_title("TL validation loss (black = baseline, colour = learning rate)")
    if norm:
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[0], label="tl_lr")
    d = trials.dropna(subset=["tl_best_val"]) if "tl_best_val" in trials else pd.DataFrame()
    if len(d):
        sc = axes[1].scatter(d["tl_lr"], d["tl_best_val"], c=np.log2(d["tl_batch_size"]), cmap="plasma", s=40, edgecolor="k", lw=0.3)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("tl_lr"); axes[1].set_ylabel("best validation NLL")
        fig.colorbar(sc, ax=axes[1], label="log2(tl_batch_size)")
        axes[1].set_title("Best validation loss vs learning rate")
    savefig(fig, path)


def fig_rl_curves(trials, root, objective, path):
    cdir = root / "analysis" / "cache"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    d = trials.dropna(subset=[objective]) if objective in trials else trials
    rank = d[objective].rank(pct=True) if len(d) else pd.Series(dtype=float)
    stage_rows = []
    for idx, t in trials.iterrows():
        f = cdir / f"{t['trial_id']}_rl_curve.csv"
        if not f.exists():
            continue
        c = pd.read_csv(f)
        sm = c["score"].rolling(max(5, len(c) // 50), min_periods=1).mean()
        col = "k" if t["is_baseline"] else plt.cm.viridis(rank.get(idx, 0.5))
        axes[0].plot(c["gstep"], sm, color=col, lw=2 if t["is_baseline"] else 0.9, alpha=0.9 if t["is_baseline"] else 0.55)
        steps = c.groupby("stage")["step"].max()
        stage_rows.append((t["trial_id"], steps, t["is_baseline"]))
    if not stage_rows:
        plt.close(fig)
        return
    axes[0].set_xlabel("cumulative RL step"); axes[0].set_ylabel("mean training score (smoothed)")
    axes[0].set_title("RL training trajectories (colour = final objective rank, black = baseline)\n"
                      "scores use each trial's own scoring windows: compare shapes, not heights")
    # stage lengths: shows which stages were gated out early vs hit their cap
    sel = stage_rows[:40]
    bottoms = np.zeros(len(sel))
    for s in range(1, 6):
        vals = np.array([r[1].get(s, 0) for r in sel], float)
        axes[1].barh(range(len(sel)), vals, left=bottoms, label=f"stage {s}")
        bottoms += vals
    axes[1].set_yticks(range(len(sel)))
    axes[1].set_yticklabels([r[0] for r in sel], fontsize=6)
    axes[1].set_xlabel("steps run"); axes[1].legend(frameon=False, fontsize=7)
    axes[1].set_title("Steps per curriculum stage\n(missing stages = curriculum terminated early)")
    savefig(fig, path)


def fig_properties(root, trials, picks, path):
    cdir = root / "analysis" / "cache"
    ref_df = pd.DataFrame([mol_props(m) for m in make_ref(load_ref_smiles(root))["mols"]])
    props = [("mw", "MW"), ("logp", "cLogP"), ("tpsa", "TPSA"), ("qed", "QED"),
             ("sa", "SA score"), ("max_sim_ref", "max Tanimoto to known inhibitors")]
    props = [p for p in props if not (p[0] == "sa" and SA is None)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    import seaborn as sns
    for ax, (k, lab) in zip(axes.ravel(), props):
        if k != "max_sim_ref":
            sns.kdeplot(ref_df[k], ax=ax, color="k", lw=2.5, label="known inhibitors", warn_singular=False)
        for tid, name, col in picks:
            f = cdir / f"{tid}_rl.csv"
            if f.exists():
                m = pd.read_csv(f)
                if k in m and m[k].notna().sum() > 5:
                    sns.kdeplot(m[k].dropna(), ax=ax, color=col, label=name, warn_singular=False)
        ax.set_xlabel(lab)
        ax.set_ylabel("")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Property distributions of sampled molecules", y=1.0)
    savefig(fig, path)


def fig_parallel(cfg, hps, objective, path, k=10):
    d = cfg[~cfg["is_baseline"]].dropna(subset=[objective]).sort_values(objective, ascending=False)
    if len(d) < 3 or not hps:
        return
    top = d.head(k)
    X = encode(cfg, hps)
    Xn = (X - X.min()) / (X.max() - X.min()).replace(0, 1)
    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(hps)), 4.5))
    xs = range(len(hps))
    for i in d.index:
        ax.plot(xs, Xn.loc[i, hps], color="#bbbbbb", lw=0.6, alpha=0.5)
    cm = plt.cm.viridis
    for rank, i in enumerate(top.index):
        ax.plot(xs, Xn.loc[i, hps], color=cm(1 - rank / max(k - 1, 1)), lw=1.8, alpha=0.95)
    for i in cfg.index[cfg["is_baseline"]]:
        ax.plot(xs, Xn.loc[i, hps], color="#d62728", lw=2.2, ls="--", label="baseline")
    ax.set_xticks(list(xs)); ax.set_xticklabels(hps, rotation=60, ha="right", fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["low", "high"])
    ax.set_title(f"Top {k} configurations (bright = best) over all {len(d)}; axes normalised, log-scaled where applicable")
    ax.legend(frameon=False)
    savefig(fig, path)


def fig_cost(trials, objective, path):
    d = trials.dropna(subset=[objective, "run_t_total_s"]) if "run_t_total_s" in trials else pd.DataFrame()
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].scatter(d["run_t_total_s"] / 3600, d[objective], c=np.where(d["is_baseline"], "#d62728", "#4c72b0"), s=35)
    axes[0].set_xlabel("wall time (h)"); axes[0].set_ylabel(objective); axes[0].set_title("Objective vs compute cost")
    axes[1].scatter(d["est_hours"], d["run_t_total_s"] / 3600, s=30, color="#55a868")
    lim = [0, max(d["est_hours"].max(), (d["run_t_total_s"] / 3600).max()) * 1.05]
    axes[1].plot(lim, lim, "k:", lw=1)
    axes[1].set_xlabel("estimated (h)"); axes[1].set_ylabel("actual (h)"); axes[1].set_title("Wall-time estimate check")
    savefig(fig, path)


# ══════════════════════════════════════════════════════════════════════════════
# t-SNE chemical space
# ══════════════════════════════════════════════════════════════════════════════

def tanimoto_distance_matrix(X):
    X = X.astype(np.float32)
    inter = X @ X.T
    a = X.sum(1)
    union = a[:, None] + a[None, :] - inter
    sim = np.divide(inter, union, out=np.ones_like(inter), where=union > 0)
    d = 1.0 - sim
    np.fill_diagonal(d, 0.0)
    return d


def fig_tsne(root, picks, ref_smiles, path_prefix, per_trial, perplexity, seed=0, include_tl_of=None):
    """One shared t-SNE embedding of known inhibitors + samples of the chosen trials
    (Tanimoto distance on Morgan r2 fingerprints), shown three ways."""
    from sklearn.manifold import TSNE
    from scipy.stats import gaussian_kde
    cdir = root / "analysis" / "cache"
    rng = np.random.default_rng(seed)
    ref = make_ref(ref_smiles)
    labels, smis, extra = [], [], []
    for s in ref["smiles"]:
        labels.append("Known GlpG inhibitors"); smis.append(s); extra.append(np.nan)
    groups = [("Known GlpG inhibitors", "k")]

    def add(tid, label, tag="rl"):
        f = cdir / f"{tid}_{tag}.csv"
        if not f.exists():
            return False
        m = pd.read_csv(f)
        m = m[m["novel"]] if "novel" in m else m
        if m.empty:
            return False
        m = m.sample(min(per_trial, len(m)), random_state=int(rng.integers(1 << 30)))
        smis.extend(m["smiles"]); labels.extend([label] * len(m))
        extra.extend(m["qed"] if "qed" in m else [np.nan] * len(m))
        return True

    for tid, name, col in picks:
        if add(tid, name):
            groups.append((name, col))
    if include_tl_of and add(include_tl_of, "TL model only (best trial, no RL)", "tl"):
        groups.append(("TL model only (best trial, no RL)", "#7f7f7f"))
    if len(groups) < 2:
        print("  (no samples for t-SNE)")
        return

    mols = [Chem.MolFromSmiles(s) for s in smis]
    keep = [i for i, m in enumerate(mols) if m is not None]
    mols = [mols[i] for i in keep]
    labels = np.array(labels)[keep]; extra = np.array(extra)[keep]
    X = fp_numpy(mols)
    D = tanimoto_distance_matrix(X)
    print(f"  t-SNE on {len(mols)} molecules ...")
    kw = dict(n_components=2, metric="precomputed", init="random", learning_rate="auto",
              perplexity=min(perplexity, (len(mols) - 1) / 3), random_state=seed)
    try:
        emb = TSNE(max_iter=1500, **kw).fit_transform(D)          # scikit-learn >= 1.5
    except TypeError:
        emb = TSNE(n_iter=1500, **kw).fit_transform(D)
    pd.DataFrame({"x": emb[:, 0], "y": emb[:, 1], "group": labels, "smiles": [Chem.MolToSmiles(m) for m in mols]}) \
        .to_csv(str(path_prefix) + "_coordinates.csv", index=False)

    is_ref = labels == "Known GlpG inhibitors"
    # (A) everything on one axis
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    for name, col in groups[1:]:
        m = labels == name
        ax.scatter(emb[m, 0], emb[m, 1], s=7, alpha=0.5, color=col, label=name, linewidths=0)
    ax.scatter(emb[is_ref, 0], emb[is_ref, 1], s=45, marker="*", color="k", edgecolor="w", lw=0.5,
               label="Known GlpG inhibitors", zorder=5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.set_title("Chemical space (Morgan r2, Tanimoto): known inhibitors vs generated molecules")
    ax.legend(frameon=False, markerscale=2.5, fontsize=8, loc="best")
    savefig(fig, str(path_prefix) + "_overlay.png")

    # (B) small multiples, same embedding, reference density as contours
    gen = groups[1:]
    ncol = min(3, len(gen))
    nrow = int(np.ceil(len(gen) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.4 * nrow), squeeze=False)
    gx, gy = np.mgrid[emb[:, 0].min():emb[:, 0].max():120j, emb[:, 1].min():emb[:, 1].max():120j]
    kde = None
    if is_ref.sum() > 5:
        try:
            kde = gaussian_kde(emb[is_ref].T)(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        except Exception:
            kde = None
    for ax, (name, col) in zip(axes.ravel(), gen):
        ax.scatter(emb[:, 0], emb[:, 1], s=3, color="#dddddd", linewidths=0)
        m = labels == name
        ax.scatter(emb[m, 0], emb[m, 1], s=8, color=col, alpha=0.7, linewidths=0)
        ax.scatter(emb[is_ref, 0], emb[is_ref, 1], s=22, marker="*", color="k", edgecolor="w", lw=0.3, zorder=5)
        if kde is not None:
            ax.contour(gx, gy, kde, levels=4, colors="k", linewidths=0.6, alpha=0.6)
        ax.set_title(name, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[len(gen):]:
        ax.axis("off")
    fig.suptitle("Same embedding, one model at a time (★ = known inhibitors, contours = their density)", y=1.0)
    savefig(fig, str(path_prefix) + "_facets.png")

    # (C) generated molecules coloured by QED
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    g = ~is_ref
    sc = ax.scatter(emb[g, 0], emb[g, 1], c=extra[g], cmap="RdYlGn", vmin=0.2, vmax=0.9, s=7, linewidths=0)
    ax.scatter(emb[is_ref, 0], emb[is_ref, 1], s=40, marker="*", color="k", edgecolor="w", lw=0.4, zorder=5)
    fig.colorbar(sc, label="QED")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Generated molecules coloured by drug-likeness (QED)")
    savefig(fig, str(path_prefix) + "_qed.png")


# ══════════════════════════════════════════════════════════════════════════════
def load_ref_smiles(root: Path):
    df = pd.read_csv(root / "shared" / "GlpG.csv")
    col = [c for c in df.columns if c.lower() == "smiles"][0]
    return df[col].dropna().tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="experiment directory made by hpo_setup.py")
    ap.add_argument("--objective", default="rl_scaffold_yield_per1000",
                    help="column of trial_metrics.csv to maximise (e.g. rl_good_per1000, rl_ref_coverage)")
    ap.add_argument("--top-k", type=int, default=5, help="configs shown in t-SNE / property plots")
    ap.add_argument("--tsne-per-trial", type=int, default=600)
    ap.add_argument("--perplexity", type=float, default=40)
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--recompute", action="store_true", help="ignore cached per-molecule tables")
    ap.add_argument("--skip-tsne", action="store_true")
    a = ap.parse_args()

    root = Path(a.root).resolve()
    out, figs = root / "analysis", root / "analysis" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(exist_ok=True)
    exp = json.loads((root / "experiment.json").read_text())
    trials = pd.read_csv(root / "trials.csv")
    ref_smiles = load_ref_smiles(root)
    print(f"{len(trials)} trials, {len(ref_smiles)} reference molecules; SA scorer: {'yes' if SA else 'NO (SA criterion skipped)'}")

    # ── evaluate every trial ────────────────────────────────────────────────
    jobs = [(r.to_dict(), str(root), ref_smiles, a.recompute) for _, r in trials.iterrows()]
    if a.n_jobs > 1:
        with ProcessPoolExecutor(a.n_jobs) as ex:
            res = list(ex.map(evaluate_trial, jobs))
    else:
        res = [evaluate_trial(j) for j in jobs]
    metrics = pd.DataFrame(res)
    tm = trials.merge(metrics, on="trial_id", how="left")
    tm.to_csv(out / "trial_metrics.csv", index=False)
    obj = a.objective
    if obj not in tm.columns:
        sys.exit(f"objective '{obj}' not in metrics; available: {[c for c in tm.columns if c.startswith('rl_')]}")
    n_ok = tm[obj].notna().sum()
    print(f"{n_ok}/{len(tm)} trials have evaluation samples; statuses: {tm['status'].value_counts().to_dict()}")
    if n_ok == 0:
        sys.exit("No evaluated trials yet - nothing to analyse.")

    # ── per-configuration summary (mean/sd over seeds) ──────────────────────
    hps = hp_columns(tm, exp.get("search_space"))
    num_cols = [c for c in tm.columns if c.startswith(("rl_", "tl_")) and pd.api.types.is_numeric_dtype(tm[c])
                and c not in hps]
    agg = tm.groupby("config_id").agg({**{c: "mean" for c in num_cols},
                                       **{h: "first" for h in hps},
                                       "is_baseline": "first", "trial_id": "count"}).rename(columns={"trial_id": "n_seeds"})
    agg[obj + "_sd"] = tm.groupby("config_id")[obj].std(ddof=0).fillna(0)
    cfg = agg.reset_index().sort_values(obj, ascending=False)
    cfg.to_csv(out / "config_summary.csv", index=False)

    base = tm.loc[tm["is_baseline"], obj].dropna()
    base_mu = base.mean() if len(base) else None
    noise = base.std(ddof=0) if len(base) > 1 else np.nan

    # ── figures ─────────────────────────────────────────────────────────────
    print("Figures:")
    fig_leaderboard(cfg.dropna(subset=[obj]), obj, base, figs / "01_leaderboard.png")
    fig_effects(cfg.dropna(subset=[obj]), hps, obj, base_mu, figs / "02_hyperparameter_effects.png")
    imp = fig_importance(cfg.dropna(subset=[obj]), hps, obj, figs / "03_hyperparameter_importance.png")
    fig_parallel(cfg.dropna(subset=[obj]), hps, obj, figs / "04_parallel_coordinates.png")
    fig_pareto(cfg, obj, figs / "05_yield_vs_diversity.png")
    if "tl_lr" in tm and "tl_batch_size" in tm:
        fig_tl_curves(tm, root, figs / "06_tl_validation_curves.png")
    fig_rl_curves(tm, root, obj, figs / "07_rl_trajectories.png")
    fig_cost(tm, obj, figs / "08_cost.png")

    # picks for property / t-SNE plots: baseline (seed 1) + top-k configs (best seed each)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]
    picks = []
    b0 = tm[tm["is_baseline"] & tm[obj].notna()]
    if len(b0):
        picks.append((b0.iloc[0]["trial_id"], "baseline", "#d62728"))
    best_trials = (tm[~tm["is_baseline"] & tm[obj].notna()].sort_values(obj, ascending=False)
                   .drop_duplicates("config_id").head(a.top_k))
    for i, (_, r) in enumerate(best_trials.iterrows()):
        picks.append((r["trial_id"], f"{r['config_id']} (top {i + 1}, {r[obj]:.0f})", palette[i % len(palette)]))
    if picks:
        fig_properties(root, tm, picks, figs / "09_property_distributions.png")
        if not a.skip_tsne:
            try:
                fig_tsne(root, picks, ref_smiles, figs / "10_tsne", a.tsne_per_trial, a.perplexity,
                         include_tl_of=best_trials.iloc[0]["trial_id"] if len(best_trials) else None)
            except ImportError:
                print("  scikit-learn missing: skipping t-SNE (pip install scikit-learn)")

    # ── summary text + hand-off for the next round ──────────────────────────
    best = cfg[~cfg["is_baseline"]].dropna(subset=[obj]).head(1)
    lines = [f"Experiment: {root.name}", f"Objective : {obj}",
             f"Baseline  : {base_mu:.1f}" + (f" ± {noise:.1f} (seed-to-seed SD, n={len(base)})" if not np.isnan(noise) else " (single seed: no noise estimate)")
             if base_mu is not None else "Baseline  : n/a", ""]
    if len(best):
        b = best.iloc[0]
        gain = (b[obj] - base_mu) if base_mu is not None else np.nan
        sig = ("; exceeds ~2 SD of baseline noise" if (not np.isnan(noise) and gain > 2 * noise)
               else "; within baseline noise, treat as unproven" if not np.isnan(noise) else "")
        lines.append(f"Best config {b['config_id']}: {b[obj]:.1f}  (Δ vs baseline {gain:+.1f}{sig})")
        best_hp = {h: (b[h].item() if hasattr(b[h], "item") else b[h]) for h in hps}
        lines.append("  " + json.dumps(best_hp))
        (out / "best_config.json").write_text(json.dumps(best_hp, indent=2))
        fixed = " ".join(f"{k}={json.dumps(v)}" for k, v in best_hp.items() if k.startswith("tl_"))
        if fixed:
            lines.append(f"\nTo carry the best TL settings into an RL-only round:\n  python hpo_setup.py --space rl --fixed {fixed} ...")
    if imp is not None:
        lines += ["", "Most influential hyperparameters:"] + [f"  {k:22s} {v:.3f}" for k, v in imp.head(6).items()]
    if "run_t_rl_s" in tm and "rl_total_steps" in tm:
        d = tm.dropna(subset=["run_t_rl_s", "rl_total_steps"])
        d = d[d["rl_total_steps"] > 0]
        if len(d):
            sps = (d["run_t_rl_s"] / d["rl_total_steps"] / (d["rl_batch_size"] / 100)).median()
            lines += ["", f"Measured RL cost: {sps:.2f} s per step per 100 molecules of batch -> use --sec-per-step-100 {sps:.2f} in hpo_setup.py"]
    fail = tm[~tm["status"].isin(["ok"])]
    if len(fail):
        lines += ["", f"{len(fail)} trials not 'ok': " + ", ".join(f"{t}({s})" for t, s in zip(fail.trial_id, fail.status))]
    short = tm[(tm["rl_stages_completed"] < 5)] if "rl_stages_completed" in tm else []
    if len(short):
        lines += [f"{len(short)} trials did not finish all 5 curriculum stages (a gated stage hit max_steps): "
                  + ", ".join(short.trial_id)]
    (out / "summary.txt").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))

    html = ["<html><body style='font-family:sans-serif;max-width:1100px;margin:auto'>",
            f"<h1>{root.name}</h1><pre>{chr(10).join(lines)}</pre>"]
    for f in sorted(figs.glob("*.png")):
        html.append(f"<h3>{f.stem}</h3><img src='figures/{f.name}' style='max-width:100%'>")
    html.append("</body></html>")
    (out / "index.html").write_text("\n".join(html))
    print(f"\nOpen {out/'index.html'} (or the PNGs in {figs}).")


if __name__ == "__main__":
    main()
