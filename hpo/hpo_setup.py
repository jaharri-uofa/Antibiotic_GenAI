#!/usr/bin/env python3
"""
hpo_setup.py  -  build a hyperparameter-optimisation experiment for the
REINVENT4 PubChem-RL -> GlpG transfer-learning -> curriculum-RL pipeline.

What it does
------------
1. Creates a descriptively named experiment directory, e.g.
       hpo_glpg_20261222_all_n32/
2. Samples N hyperparameter configurations (scrambled Sobol sequence = better
   coverage than random for the same budget) from the search space below, always
   adding the un-modified baseline (Gen.py defaults) with replicate seeds.
3. Writes one self-contained trial directory per (config, seed) containing
   hparams.json and a Slurm script (run_trial.sh) that runs
       TL -> curriculum RL -> evaluation sampling
4. Estimates the wall time of each trial from its hyperparameters (RL length and
   batch size dominate) so slow configurations get longer --time requests.
5. Writes submit_all.sh: runs the shared Stage-1 (PubChem RL prep, identical for
   every trial) once, then submits every trial with --dependency on it, then an
   analysis job that runs when everything has finished.

Typical use
-----------
    python hpo_setup.py --name glpg --space all --n-trials 32 \
        --prior reinvent_pubchem.prior --smiles-csv GlpG.csv \
        --account def-aminpour --email you@ualberta.ca

    python hpo_setup.py ... --smoke          # 3-trial pipeline test, ~1 h total
    cd hpo_glpg_*/ && bash submit_all.sh

Staged tuning (recommended; TL is cheap, RL is expensive):
    python hpo_setup.py --name glpg_tl --space tl --n-trials 24 ...
    # ...analyse, pick best TL settings, then:
    python hpo_setup.py --name glpg_rl --space rl --n-trials 32 \
        --fixed tl_lr=3e-4 tl_batch_size=50 ...
"""

import argparse
import ast
import csv
import datetime as dt
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
# Search space.   (name, group, kind, spec)
#   kind: loguniform (lo,hi) | uniform (lo,hi) | choice [values]
# Groups: tl | rl | cl (curriculum) | df (diversity filter) | inc (inception)
# Ranges are centred (log-scale where sensible) on the current Gen.py values so
# the baseline sits inside the space.
# ══════════════════════════════════════════════════════════════════════════════
SPACE = [
    # ── Transfer learning (cheap: minutes per trial) ──────────────────────────
    ("tl_lr",               "tl",  "loguniform", (1e-5, 1e-3)),
    ("tl_batch_size",       "tl",  "choice",     [32, 50, 100, 200]),
    ("tl_num_epochs",       "tl",  "choice",     [25, 50, 100]),
    ("tl_gamma",            "tl",  "uniform",    (0.80, 1.0)),
    ("tl_step",             "tl",  "choice",     [5, 10, 20]),
    ("tl_randomize_smiles", "tl",  "choice",     [True, False]),
    ("tl_checkpoint",       "tl",  "choice",     ["best_val", "last"]),
    # ── Reinforcement learning core ──────────────────────────────────────────
    ("rl_sigma",            "rl",  "choice",     [64, 128, 256, 512]),
    ("rl_rate",             "rl",  "loguniform", (2e-5, 1e-3)),
    ("rl_batch_size",       "rl",  "choice",     [100, 256, 512]),
    ("rl_temperature",      "rl",  "uniform",    (0.8, 1.4)),
    # ── Curriculum / scoring ─────────────────────────────────────────────────
    ("cl_tight_scale",      "cl",  "uniform",    (0.6, 1.6)),
    ("cl_gate_max_score",   "cl",  "uniform",    (0.60, 0.90)),
    ("cl_final_max_steps",  "cl",  "choice",     [1000, 2500, 5000]),
    ("w_sa",                "cl",  "uniform",    (0.4, 1.5)),
    ("w_qed",               "cl",  "uniform",    (0.2, 1.0)),
    # ── Diversity filter (final stage) ───────────────────────────────────────
    ("df_type",             "df",  "choice",     ["ScaffoldSimilarity", "IdenticalMurckoScaffold"]),
    ("df_bucket_size",      "df",  "choice",     [25, 50, 100, 200]),
    ("df_minscore",         "df",  "uniform",    (0.4, 0.9)),
    ("df_minsimilarity",    "df",  "uniform",    (0.2, 0.6)),
    # ── Inception memory seeded with the known inhibitors ────────────────────
    ("inception",           "inc", "choice",     [False, True]),
    ("inception_memory",    "inc", "choice",     [50, 100, 200]),
    ("inception_sample",    "inc", "choice",     [10, 20]),
]

PRESETS = {
    "tl":  ["tl"],
    "rl":  ["rl", "cl", "df", "inc"],
    "all": ["tl", "rl", "cl", "df", "inc"],
}

# Curriculum caps in Gen.py (stages 1-4), used only for the wall-time estimate.
GATED_STAGE_MAX_STEPS = [300, 500, 500, 500]

# --smoke overrides: shrink everything so the whole pipeline runs in minutes.
SMOKE_OVERRIDES = {
    "tl_num_epochs": 4, "tl_save_every": 2, "tl_sample_batch_size": 200,
    "cl_step_scale": 0.02, "cl_final_min_steps": 5, "cl_final_max_steps": 20,
}

MODULES = ("StdEnv/2023 openbabel/3.1.1 gcc/12.3 cmake cuda/12.6 python/3.11.5 "
           "scipy-stack/2023b rdkit/2024.09.6 python-build-bundle/2025b")


# ══════════════════════════════════════════════════════════════════════════════
def load_default_hp(gen_script: Path) -> dict:
    """Read DEFAULT_HP out of Gen_hpo.py without importing it (it runs main())."""
    tree = ast.parse(gen_script.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "DEFAULT_HP" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"DEFAULT_HP not found in {gen_script}")


def sample_configs(params, n, seed):
    """Scrambled Sobol design over `params`; returns list of {name: value}."""
    from scipy.stats import qmc
    d = len(params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # non-power-of-2 balance warning
        u = qmc.Sobol(d=d, scramble=True, seed=seed).random(n)
    configs = []
    for row in u:
        cfg = {}
        for x, (name, _g, kind, spec) in zip(row, params):
            if kind == "loguniform":
                lo, hi = spec
                cfg[name] = float(10 ** (math.log10(lo) + x * (math.log10(hi) - math.log10(lo))))
            elif kind == "uniform":
                lo, hi = spec
                cfg[name] = float(lo + x * (hi - lo))
            elif kind == "choice":
                v = spec[min(int(x * len(spec)), len(spec) - 1)]
                cfg[name] = v
            else:
                raise ValueError(kind)
        configs.append(cfg)
    return configs


def estimate_walltime_s(hp: dict, a) -> float:
    """Rough wall-time model. Calibrate with --sec-per-step-100 after a pilot
    (the analysis script prints the measured value)."""
    batch = hp["rl_batch_size"]
    sec_per_step = a.sec_per_step_100 * batch / 100.0
    gated = sum(c * hp["cl_step_scale"] * a.gated_frac for c in GATED_STAGE_MAX_STEPS)
    rl_steps = gated + hp["cl_final_max_steps"]
    t_rl = rl_steps * sec_per_step
    t_tl = hp["tl_num_epochs"] * a.sec_per_tl_epoch
    t_eval = 600 + a.n_eval * 0.02
    t_overhead = 300
    return (t_rl + t_tl + t_eval + t_overhead) * a.time_safety


def fmt_slurm_time(seconds: float, floor_h=1.0, cap_h=72.0) -> str:
    h = min(max(seconds / 3600.0, floor_h), cap_h)
    h = math.ceil(h * 2) / 2                       # round up to 30 min
    total_min = int(h * 60)
    d, rem = divmod(total_min, 24 * 60)
    hh, mm = divmod(rem, 60)
    return f"{d}-{hh:02d}:{mm:02d}:00"


def parse_fixed(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Script templates
# ══════════════════════════════════════════════════════════════════════════════
def sbatch_header(a, job, outdir, time, gpu=True, mail="FAIL", cpus=None, mem=None):
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job}",
        f"#SBATCH --output={outdir}/slurm_%j.out",
        f"#SBATCH --error={outdir}/slurm_%j.err",
    ]
    if gpu:
        lines.append(f"#SBATCH --gpus={a.gpu}")
    lines += [
        f"#SBATCH --mem={mem or a.mem}",
        f"#SBATCH --cpus-per-task={cpus or a.cpus}",
        f"#SBATCH --time={time}",
        f"#SBATCH --account={a.account}",
    ]
    if a.email:
        lines += [f"#SBATCH --mail-type={mail}", f"#SBATCH --mail-user={a.email}"]
    return "\n".join(lines) + "\n"


ENV_BLOCK = f"""
echo "Loading modules..."
module --force purge
module load {MODULES}
source ~/reinvent4/bin/activate
export PATH=$HOME/.local/bin:$PATH
"""


def prep_script(a, root: Path):
    return sbatch_header(a, f"{a.name}_prep", root / "shared", a.prep_time) + f"""
# Stage 1 (PubChem RL prep) does not depend on any tuned hyperparameter, so it is
# run once here and shared by every trial.
set -uo pipefail
cd "{root}/shared"
{ENV_BLOCK}
if [[ ! -e Stage_1_RL_prep/RL_prep.chkpt ]]; then
    python "{root}/scripts/Gen_hpo.py" --stage RL_prep --prior reinvent_pubchem.prior || exit 1
    cd Stage_1_RL_prep
    reinvent -l RL_prep.log RL_prep.toml
    echo "reinvent exit code: $?"
fi
[[ -e "{root}/shared/Stage_1_RL_prep/RL_prep.chkpt" ]] || {{ echo "RL_prep.chkpt missing"; exit 1; }}
echo "Stage 1 done."
"""


def trial_script(a, root: Path, tdir: Path, trial_id: str, seed: int, time: str, n_eval: int):
    return sbatch_header(a, f"{a.name}_{trial_id}", tdir, time) + f"""
set -uo pipefail
ROOT="{root}"
cd "{tdir}"
SEED={seed}
GEN="$ROOT/scripts/Gen_hpo.py"
PREP_CKPT="$ROOT/shared/Stage_1_RL_prep/RL_prep.chkpt"
N_EVAL={n_eval}
CLEAN={0 if a.keep_ckpts else 1}
T0=$(date +%s)
echo "Trial {trial_id}  seed $SEED  host $(hostname)"
cat hparams.json
{ENV_BLOCK}
fail() {{
    echo "FAILED at stage: $1"
    printf '{{"status": "failed", "stage": "%s", "seconds": %d}}\\n' "$1" $(( $(date +%s) - T0 )) > status.json
    exit 1
}}
[[ -e "$PREP_CKPT" ]] || fail prep_checkpoint_missing

# ── Stage 2: transfer learning ───────────────────────────────────────────────
python "$GEN" --stage TL --checkpoint "$PREP_CKPT" --smiles_csv GlpG.csv --hparams hparams.json || fail tl_config
( cd Stage_2_TL && reinvent -s $SEED -l TL.log TL.toml ); TL_EXIT=$?
[[ $TL_EXIT -eq 0 ]] || fail tl_run
T_TL=$(date +%s)

# ── Stage 3: curriculum RL ───────────────────────────────────────────────────
python "$GEN" --stage RL_gen --prior reinvent_pubchem.prior --smiles_csv GlpG.csv --hparams hparams.json || fail rl_config
( cd Stage_3_RLgen && reinvent -s $SEED -l RL_gen.log RL_gen.toml ); RL_EXIT=$?
T_RL=$(date +%s)
echo "RL exit code: $RL_EXIT"

# ── Evaluation: sample the final models (unbiased by the RL trajectory) ──────
TL_CKPT=$(ls -v Stage_3_RLgen/TL_reinvent.model.*.chkpt 2>/dev/null | tail -1)
RL_CKPT=$(ls -v Stage_3_RLgen/RL_gen_stage*.chkpt 2>/dev/null | tail -1)
echo "TL checkpoint: $TL_CKPT"
echo "RL checkpoint: $RL_CKPT"
mkdir -p Eval
write_sampling_toml() {{   # $1 tag  $2 model
cat > "Eval/sample_$1.toml" <<EOF
run_type = "sampling"
device = "cuda:0"

[parameters]
model_file = "$(realpath "$2")"
output_file = "sample_$1.csv"
num_smiles = $N_EVAL
unique_molecules = false
randomize_smiles = true
EOF
}}
if [[ -n "$TL_CKPT" ]]; then
    write_sampling_toml tl "$TL_CKPT"
    ( cd Eval && reinvent -s $SEED -l sample_tl.log sample_tl.toml ) || echo "TL sampling failed"
fi
if [[ -n "$RL_CKPT" ]]; then
    write_sampling_toml rl "$RL_CKPT"
    ( cd Eval && reinvent -s $SEED -l sample_rl.log sample_rl.toml ) || echo "RL sampling failed"
fi
T_END=$(date +%s)

# ── Disk clean-up: drop the intermediate epoch checkpoints and prior copies ──
if [[ $CLEAN -eq 1 ]]; then
    keep=$(basename "$TL_CKPT" 2>/dev/null || echo none)
    find Stage_2_TL -name 'TL_reinvent.model.*.chkpt' ! -name "$keep" -delete 2>/dev/null
    rm -f Stage_2_TL/RL_prep.chkpt Stage_3_RLgen/reinvent_pubchem.prior
fi

STATUS=ok; [[ $RL_EXIT -eq 0 && -n "$RL_CKPT" ]] || STATUS=partial
printf '{{"status": "%s", "seed": %d, "rl_exit": %d, "t_tl_s": %d, "t_rl_s": %d, "t_eval_s": %d, "t_total_s": %d, "rl_checkpoint": "%s", "tl_checkpoint": "%s"}}\\n' \\
    "$STATUS" $SEED $RL_EXIT $(( T_TL - T0 )) $(( T_RL - T_TL )) $(( T_END - T_RL )) $(( T_END - T0 )) "$RL_CKPT" "$TL_CKPT" > status.json
echo "Trial finished: $STATUS  ($(( T_END - T0 )) s)"
"""


def analysis_script(a, root: Path):
    return sbatch_header(a, f"{a.name}_analysis", root / "analysis", a.analysis_time,
                         gpu=False, mail="END,FAIL", cpus=a.analysis_cpus, mem=a.analysis_mem) + f"""
set -uo pipefail
cd "{root}"
{ENV_BLOCK}
python - <<'EOF' || {{ echo "Missing python packages. On the LOGIN node run: source ~/reinvent4/bin/activate && pip install scikit-learn seaborn tensorboard"; exit 1; }}
import sklearn, seaborn, rdkit, pandas, matplotlib
EOF
mkdir -p analysis
python scripts/hpo_analysis.py --root "{root}"
"""


# ══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="glpg", help="short experiment label used in the directory name")
    ap.add_argument("--space", default="all",
                    help="tl | rl | all, or comma-separated groups from {tl,rl,cl,df,inc}")
    ap.add_argument("--n-trials", type=int, default=32, help="number of sampled configurations (baseline is extra)")
    ap.add_argument("--baseline-replicates", type=int, default=3, help="seeds for the un-modified baseline")
    ap.add_argument("--replicates", type=int, default=1, help="seeds per sampled configuration")
    ap.add_argument("--seed", type=int, default=0, help="seed of the Sobol design")
    ap.add_argument("--fixed", nargs="*", default=[], metavar="KEY=VALUE",
                    help="hyperparameters held fixed for every trial (e.g. best TL settings)")
    ap.add_argument("--root", default=".", help="where to create the experiment directory")

    ap.add_argument("--prior", required=True, help="reinvent_pubchem.prior")
    ap.add_argument("--smiles-csv", required=True, help="GlpG.csv (column 'smiles')")
    ap.add_argument("--gen-script", default=str(Path(__file__).with_name("Gen_hpo.py")))
    ap.add_argument("--analysis-script", default=str(Path(__file__).with_name("hpo_analysis.py")))

    ap.add_argument("--account", default="def-aminpour")
    ap.add_argument("--email", default="")
    ap.add_argument("--gpu", default="h100_3g.40gb:1")
    ap.add_argument("--mem", default="16G")
    ap.add_argument("--cpus", type=int, default=1)

    ap.add_argument("--n-eval", type=int, default=5000, help="molecules sampled from each final model")
    ap.add_argument("--sec-per-step-100", type=float, default=1.0,
                    help="RL seconds per step per 100 molecules of batch (calibrate after a pilot)")
    ap.add_argument("--sec-per-tl-epoch", type=float, default=15.0)
    ap.add_argument("--gated-frac", type=float, default=0.5,
                    help="fraction of the cap that gated stages 1-4 typically use")
    ap.add_argument("--time-safety", type=float, default=1.5, help="multiplier on the time estimate")
    ap.add_argument("--max-hours", type=float, default=72.0)
    ap.add_argument("--min-hours", type=float, default=1.0)
    ap.add_argument("--prep-time", default="0-04:00:00")
    ap.add_argument("--analysis-time", default="0-02:00:00")
    ap.add_argument("--analysis-cpus", type=int, default=4)
    ap.add_argument("--analysis-mem", default="32G")
    ap.add_argument("--keep-ckpts", action="store_true", help="keep every TL epoch checkpoint (large!)")
    ap.add_argument("--smoke", action="store_true", help="tiny 3-trial pipeline test")
    ap.add_argument("--submit", action="store_true", help="run submit_all.sh when done")
    a = ap.parse_args()

    gen_script, analysis_script_path = Path(a.gen_script), Path(a.analysis_script)
    for p in (gen_script, Path(a.prior), Path(a.smiles_csv)):
        if not p.exists():
            sys.exit(f"ERROR: {p} not found")

    defaults = load_default_hp(gen_script)
    groups = PRESETS.get(a.space) or a.space.split(",")
    params = [p for p in SPACE if p[1] in groups]
    if not params:
        sys.exit(f"ERROR: no parameters in space '{a.space}'")
    fixed = parse_fixed(a.fixed)
    bad = [k for k in fixed if k not in defaults]
    if bad:
        sys.exit(f"ERROR: unknown --fixed keys {bad}; valid: {sorted(defaults)}")
    params = [p for p in params if p[0] not in fixed]

    n_trials, base_reps = a.n_trials, a.baseline_replicates
    n_eval = a.n_eval
    if a.smoke:
        n_trials, base_reps, a.replicates, n_eval = min(3, n_trials), 1, 1, 200
        fixed = {**fixed, **SMOKE_OVERRIDES}

    # ── directory ────────────────────────────────────────────────────────────
    stamp = dt.date.today().strftime("%Y%m%d")
    tag = "smoke" if a.smoke else f"{a.space.replace(',', '+')}_n{n_trials}"
    root = (Path(a.root) / f"hpo_{a.name}_{stamp}_{tag}").resolve()
    if root.exists():
        sys.exit(f"ERROR: {root} already exists")
    for sub in ("scripts", "shared", "trials", "analysis"):
        (root / sub).mkdir(parents=True)

    shutil.copy(gen_script, root / "scripts" / "Gen_hpo.py")
    shutil.copy(Path(__file__), root / "scripts" / "hpo_setup.py")
    if analysis_script_path.exists():
        shutil.copy(analysis_script_path, root / "scripts" / "hpo_analysis.py")
    else:
        print(f"WARNING: {analysis_script_path} not found; copy hpo_analysis.py into {root}/scripts/ later")
    shutil.copy(a.prior, root / "shared" / "reinvent_pubchem.prior")
    shutil.copy(a.smiles_csv, root / "shared" / "GlpG.csv")

    # ── trial design ─────────────────────────────────────────────────────────
    sampled = sample_configs(params, n_trials, a.seed) if params else [{}] * n_trials
    runs = []   # (config_id, replicate, seed, overrides)
    for r in range(base_reps):
        runs.append(("c000", r, 1 + r, {}))                      # baseline = Gen.py defaults
    for i, cfg in enumerate(sampled, start=1):
        for r in range(a.replicates):
            runs.append((f"c{i:03d}", r, 1000 + 10 * i + r, cfg))

    rows, submit_lines = [], []
    for config_id, rep, seed, cfg in runs:
        overrides = {**fixed, **cfg}
        full = {**defaults, **overrides}
        trial_id = f"{config_id}_s{seed}"
        t_est = estimate_walltime_s(full, a)
        time_str = "0-01:00:00" if a.smoke else fmt_slurm_time(t_est, a.min_hours, a.max_hours)
        if not a.smoke and t_est / 3600 > a.max_hours:
            print(f"WARNING: {trial_id} estimated {t_est/3600:.1f} h > cap {a.max_hours} h")

        tdir = root / "trials" / trial_id
        tdir.mkdir()
        (tdir / "hparams.json").write_text(json.dumps(overrides, indent=2))
        os.symlink("../../shared/GlpG.csv", tdir / "GlpG.csv")
        os.symlink("../../shared/reinvent_pubchem.prior", tdir / "reinvent_pubchem.prior")
        script = tdir / "run_trial.sh"
        script.write_text(trial_script(a, root, tdir, trial_id, seed, time_str, n_eval))
        script.chmod(script.stat().st_mode | stat.S_IXUSR)

        rows.append({"trial_id": trial_id, "config_id": config_id, "replicate": rep, "seed": seed,
                     "is_baseline": config_id == "c000", "est_hours": round(t_est / 3600, 2),
                     "slurm_time": time_str, **full})
        submit_lines.append(
            f'jid=$(sbatch --parsable $DEP --time={time_str} "{script}") && '
            f'echo "{trial_id},$jid" >> submitted_jobs.csv && IDS="$IDS:$jid"')

    with open(root / "trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # ── Slurm scripts ────────────────────────────────────────────────────────
    (root / "shared" / "run_prep.sh").write_text(prep_script(a, root))
    (root / "run_analysis.sh").write_text(analysis_script(a, root))
    submit = f"""#!/bin/bash
# Submits: shared Stage-1 prep (once) -> all trials (dependent on prep) -> analysis (after all trials end).
cd "{root}"
rm -f submitted_jobs.csv
DEP=""
if [[ ! -e shared/Stage_1_RL_prep/RL_prep.chkpt ]]; then
    PREP=$(sbatch --parsable shared/run_prep.sh)
    echo "prep,$PREP" >> submitted_jobs.csv
    DEP="--dependency=afterok:$PREP --kill-on-invalid-dep=yes"
    echo "Submitted Stage-1 prep: $PREP"
fi
IDS=""
{chr(10).join(submit_lines)}
sbatch --dependency=afterany$IDS run_analysis.sh
echo "Submitted {len(rows)} trials + analysis. Track with: squeue -u $USER ; cat submitted_jobs.csv"
"""
    (root / "submit_all.sh").write_text(submit)
    for s in ("submit_all.sh", "run_analysis.sh", "shared/run_prep.sh"):
        p = root / s
        p.chmod(p.stat().st_mode | stat.S_IXUSR)

    # ── provenance ───────────────────────────────────────────────────────────
    (root / "experiment.json").write_text(json.dumps({
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "args": vars(a),
        "groups": groups,
        "search_space": [{"name": n, "group": g, "kind": k, "spec": s} for n, g, k, s in params],
        "fixed": fixed,
        "defaults": defaults,
        "n_runs": len(rows),
        "n_eval": n_eval,
    }, indent=2, default=str))

    total_gpu_h = sum(r["est_hours"] for r in rows)
    print(f"\nExperiment directory : {root}")
    print(f"Search space         : {len(params)} parameters ({', '.join(p[0] for p in params)})")
    print(f"Runs                 : {len(rows)}  ({base_reps} baseline + {len(sampled)} configs x {a.replicates} seed)")
    print(f"Estimated GPU time   : {total_gpu_h:.0f} h total, longest trial {max(r['est_hours'] for r in rows):.1f} h")
    print(f"Next                 : bash {root}/submit_all.sh   (or rerun with --submit)")
    if a.submit:
        subprocess.run(["bash", str(root / "submit_all.sh")], check=True)


if __name__ == "__main__":
    main()
