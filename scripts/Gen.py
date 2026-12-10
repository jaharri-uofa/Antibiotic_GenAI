'''
Gen.py
From an input CSV of known GlpG inhibitors, generate the REINVENT4 TOML for TL and RL to generate novel GlpG inhibitors for further screening

Author: Jordan Harrison
'''

import importlib
'''
for pkg in ["reinvent", "tensorboard", "mols2grid", "seaborn", "ipywidgets"]:
    found = importlib.util.find_spec(pkg) is not None
    print(f"{'OK     ' if found else 'MISSING'} {pkg}")

    '''

# +
import os
import math
import shutil
import glob
import subprocess
import argparse
import torch
import toml
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, rdmolops
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

modules = "module load StdEnv/2023 openbabel/3.1.1 gcc/12.3 cmake cuda/12.6 python/3.11.5 scipy-stack/2023b rdkit/2024.09.6 python-build-bundle/2025b"

# ── Molecular feature extraction ───────────────────────────────────────────────

def molecule_features(smiles: str) -> dict | None:
    """
    Given a SMILES string extract molecular features
    Param: smiles string
    Output: dictionary of molecular features
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "MolecularWeight":  rdMolDescriptors.CalcExactMolWt(mol),
        "SlogP":            rdMolDescriptors.CalcCrippenDescriptors(mol)[0],
        "TPSA":             rdMolDescriptors.CalcTPSA(mol),
        "NumRotBond":       rdMolDescriptors.CalcNumRotatableBonds(mol),
        "HBondAcceptors":   rdMolDescriptors.CalcNumHBA(mol),
        "HBondDonors":      rdMolDescriptors.CalcNumHBD(mol),
        "NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol), 
    }

# ── Scoring Components ────────────────────────────────────────────────

CUSTOM_ALERT_SMARTS = [
    "[*;r{8-17}]",
    "[#8][#8]",
    "[#6;+]",
    "[#16][#16]",
    "[#7;!n][S;!$(S(=O)=O)]",
    "[#7;!n][#7;!n]",
    "C#C",
    "C(=[O,S])[O,S]",
    "[#7;!n][C;!$(C(=[O,N])[N,O])][#16;!s]",
    "[#7;!n][C;!$(C(=[O,N])[N,O])][#7;!n]",
    "[#7;!n][C;!$(C(=[O,N])[N,O])][#8;!o]",
    "[#8;!o][C;!$(C(=[O,N])[N,O])][#16;!s]",
    "[#8;!o][C;!$(C(=[O,N])[N,O])][#8;!o]",
    "[#16;!s][C;!$(C(=[O,N])[N,O])][#16;!s]",
]
 
 
def custom_alerts_component(weight=0.6):
    """Filters out molecules containing unwanted/reactive substructures."""
    return {
        "custom_alerts": {
            "endpoint": [
                {
                    "name": "Alerts",
                    "weight": weight,
                    "params": {"smarts": CUSTOM_ALERT_SMARTS},
                }
            ]
        }
    }


def qed_component(weight=0.4):
    """Drug-likeness (QED)."""
    return {"QED": {"endpoint": [{"name": "QED", "weight": weight}]}}
 
 
def molecular_weight_component(weight=0.3, low=200.0, high=500.0):
    """Keeps molecular weight within a lead/drug-like window."""
    return {
        "MolecularWeight": {
            "endpoint": [
                {
                    "name": "Molecular weight",
                    "weight": weight,
                    "transform": {
                        "type": "double_sigmoid",
                        "high": high,
                        "low": low,
                        "coef_div": high,
                        "coef_si": 20.0,
                        "coef_se": 20.0,
                    },
                }
            ]
        }
    }
 
 
def slogp_component(weight=0.2, low=1, high=4):
    """Penalizes molecules that are too hydrophilic/hydrophobic (cLogP)."""
    return {
        "SlogP": {
            "endpoint": [
                {
                    "name": "SlogP (RDKit)",
                    "weight": weight,
                    "transform": {
                        "type": "reverse_sigmoid",
                        "high": high,
                        "low": low,
                        "k": 0.5,
                    },
                }
            ]
        }
    }
 
 
def tpsa_component(weight=0.2, low=0.0, high=140.0):
    """Favors topological polar surface area compatible with permeability."""
    return {
        "TPSA": {
            "endpoint": [
                {
                    "name": "TPSA",
                    "weight": weight,
                    "transform": {
                        "type": "double_sigmoid",
                        "high": high,
                        "low": low,
                        "coef_div": high,
                        "coef_si": 20.0,
                        "coef_se": 20.0,
                    },
                }
            ]
        }
    }
 
 
def num_rot_bond_component(weight=0.2, low=0, high=10):
    """Penalizes overly flexible molecules (rotatable bond count)."""
    return {
        "NumRotBond": {
            "endpoint": [
                {
                    "name": "Number of rotatable bonds",
                    "weight": weight,
                    "transform": {
                        "type": "reverse_sigmoid",
                        "high": high,
                        "low": low,
                        "k": 0.5,
                    },
                }
            ]
        }
    }
 

def hbond_acceptors_component(weight=0.15, low=8, high=10):
    """Lipinski HB acceptor count."""
    return {
        "HBondAcceptors": {
            "endpoint": [
                {
                    "name": "Number of HB acceptors (Lipinski)",
                    "weight": weight,
                    "transform": {
                        "type": "reverse_sigmoid",
                        "high": high,
                        "low": low,
                        "k": 0.5,
                    },
                }
            ]
        }
    }
 
 
def hbond_donors_component(weight=0.15, low=0, high=4):
    """Lipinski HB donor count."""
    return {
        "HBondDonors": {
            "endpoint": [
                {
                    "name": "Number of HB donors (Lipinski)",
                    "weight": weight,
                    "transform": {
                        "type": "reverse_sigmoid",
                        "high": high,
                        "low": low,
                        "k": 0.5,
                    },
                }
            ]
        }
    }
 
 
def num_aromatic_rings_component(weight=0.15, low=0, high=3):
    """Caps the number of aromatic rings."""
    return {
        "NumAromaticRings": {
            "endpoint": [
                {
                    "name": "Number of aromatic rings",
                    "weight": weight,
                    "transform": {
                        "type": "reverse_sigmoid",
                        "high": high,
                        "low": low,
                        "k": 0.5,
                    },
                }
            ]
        }
    }
 
 
def num_stereo_centers_component(weight=0.4, low=0):
    """Discourages excess stereocenters (synthesis/QC burden)."""
    return {
        "NumAtomStereoCenters": {
            "endpoint": [
                {
                    "name": "Stereo",
                    "weight": weight,
                    "transform": {"type": "left_step", "low": low},
                }
            ]
        }
    }
 
 
def sa_score_component(weight=0.4, low=3.0, high=6.0):
    """Synthetic accessibility (Ertl & Schuffenhauer): 1 = easy, 10 = hard.
    REINVENT returns the RAW value, so it must be transformed to a 0-1 reward
    where easy -> 1. Without this transform RL would maximise the raw score,
    i.e. reward molecules that are HARD to make."""
    return {
        "SAScore": {
            "endpoint": [
                {
                    "name": "SA score",
                    "weight": weight,
                    "transform": {
                        "type": "reverse_sigmoid",
                        "low": low,
                        "high": high,
                        "k": 0.5,
                    },
                }
            ]
        }
    }


# ── Curriculum learning ────────────────────────────────────────────────────────
# Each stage ADDS components to those of the previous stage (cumulative), so the
# agent keeps what it learned while the objective gets harder. The same agent
# is carried from stage to stage by REINVENT; a checkpoint is written per stage.
#
# IMPORTANT (REINVENT4 termination logic):
#   * A stage ends early once the mean batch score >= max_score (after min_steps).
#   * If a stage hits max_steps instead, REINVENT terminates ALL remaining stages.
#   So the max_score of every gated stage must be reachable, and max_steps generous.
#   The last stage uses max_score = 1.0 (unreachable) so it simply runs to max_steps;
#   the "Terminating all stages" warning at the end of that stage is harmless.
#
# 'tight' is the +/- fractional window around the GlpG-inhibitor average for every
# windowed property. It shrinks stage by stage (loose -> tight).

BASE_WEIGHTS = {
    "alerts": 0.7, "qed": 0.4, "stereo": 0.4, "sa": 0.4,
    "mw": 0.3, "slogp": 0.25, "tpsa": 0.25,
    "rotb": 0.2, "hba": 0.15, "hbd": 0.15, "arom": 0.15,
}

CURRICULUM = [
    # 1: size only
    dict(add=["mw"],                            tight=0.50, max_score=0.80, min_steps=25, max_steps=300),
    # 2: + lipophilicity / polarity
    dict(add=["slogp", "tpsa"],                 tight=0.40, max_score=0.75, min_steps=25, max_steps=300),
    # 3: + counts (Lipinski/Veber-style)
    dict(add=["hba", "hbd", "rotb", "arom"],    tight=0.30, max_score=0.70, min_steps=25, max_steps=300),
    # 4: + structural quality
    dict(add=["alerts", "qed", "stereo"],       tight=0.25, max_score=0.65, min_steps=25, max_steps=300),
    # 5: + synthesizability, weighted up; diversity filter only here (it would
    #    depress the mean score and block the gated stages above)
    dict(add=["sa"], weights={"sa": 1.0},       tight=0.20, max_score=1.00, min_steps=500, max_steps=5000,
         diversity=True),
]


def _window(avg, tight, integer=False):
    """(low, high) = avg * (1 -/+ tight). Integer features are widened outward
    (floor/ceil) so low and high never collapse onto the same value."""
    low, high = avg * (1 - tight), avg * (1 + tight)
    if integer:
        return math.floor(low), math.ceil(high)
    return low, high


def build_component(key, avgs, tight, weight):
    """Build one scoring component by short name. avgs = [MW, SlogP, TPSA,
    RotBond, HBA, HBD, AromRings] averaged over the known GlpG inhibitors."""
    mw, slogp, tpsa, rotb, hba, hbd, arom = avgs
    if key == "mw":
        lo, hi = _window(mw, tight);               return molecular_weight_component(weight, lo, hi)
    if key == "slogp":
        lo, hi = _window(slogp, tight);            return slogp_component(weight, lo, hi)
    if key == "tpsa":
        lo, hi = _window(tpsa, tight);             return tpsa_component(weight, lo, hi)
    if key == "rotb":
        lo, hi = _window(rotb, tight, True);       return num_rot_bond_component(weight, lo, hi)
    if key == "hba":
        lo, hi = _window(hba, tight, True);        return hbond_acceptors_component(weight, lo, hi)
    if key == "hbd":
        lo, hi = _window(hbd, tight, True);        return hbond_donors_component(weight, lo, hi)
    if key == "arom":
        lo, hi = _window(arom, tight, True);       return num_aromatic_rings_component(weight, lo, hi)
    if key == "alerts":
        return custom_alerts_component(weight)
    if key == "qed":
        return qed_component(weight)
    if key == "stereo":
        return num_stereo_centers_component(weight)
    if key == "sa":
        return sa_score_component(weight)
    raise ValueError(f"Unknown component key: {key}")


def build_curriculum_stages(avgs, prefix="RL_gen"):
    """Turn CURRICULUM into the list of REINVENT [[stage]] tables."""
    stages, active = [], []
    for i, spec in enumerate(CURRICULUM, start=1):
        for key in spec["add"]:
            if key not in active:
                active.append(key)
        weights = {**BASE_WEIGHTS, **spec.get("weights", {})}

        stage = {
            "chkpt_file": f"{prefix}_stage{i}.chkpt",
            "termination": "simple",
            "max_score": spec["max_score"],
            "min_steps": spec["min_steps"],
            "max_steps": spec["max_steps"],
            "scoring": {
                "type": "geometric_mean",
                "component": [build_component(k, avgs, spec["tight"], weights[k]) for k in active],
            },
        }
        if spec.get("diversity"):
            stage["diversity_filter"] = {
                "type": "ScaffoldSimilarity",
                "bucket_size": 100,
                "minscore": 0.7,
                "minsimilarity": 0.3,
                "penalty_multiplier": 1.0,
            }
        stages.append(stage)
        print(f"Curriculum stage {i}: {', '.join(active)} "
              f"(window +/-{spec['tight']:.0%}, advance at mean score {spec['max_score']})")
    return stages


def main():

    # Reinforcement lerning on pubchem data set -> transfer learnin using GLPG inhibitors -> RL to generate novel GLPG inhibitors
    # Guard clasues in slurm script ie
        # reinvent rl (arguments?)
        # python gen.py -- smiles_csv=glpg_inhibitors.csv --stage = TL (hard code TOML file names?)
        # reinvent tl
        # python gen.py -- stage RL
        # reinvent genAI
        # python gen.py --analysis?

    parser = argparse.ArgumentParser(description='Generate REINVENT4 TOML for TL and RL to generate novel GlpG inhibitors.')

    # CSV file only required for transfer learning stage of the procedure
    parser.add_argument('--smiles_csv', required=False, help='Path to the input CSV file containing known GlpG inhibitors (column name = smiles).')

    parser.add_argument('--stage', required=True, choices=['RL_prep', 'TL', 'RL_gen'], help='Stage of the process: RL_prep, TL, or RL_gen.')

    parser.add_argument('--prior', required=False, help='Path to the prior model file.')

    parser.add_argument('--checkpoint', required=False, help='Path to prior-stage checkpoint file (used as input_model_file for TL, agent_file for RL_gen).')

    args = parser.parse_args()

    # Load necessary modules for cluster to not die
    os.system(f"{modules}")

    if args.stage == 'RL_prep':
        '''
        Setup Device
        1. Check for CUDA availability and set the device accordingly.
        2. Print the device being used.
        3. If CUDA is not available, print a warning message.
        '''

        if not os.path.exists("Stage_1_RL_prep"):
            os.mkdir("Stage_1_RL_prep")

        shutil.copy(args.prior, "Stage_1_RL_prep/")
        os.chdir("Stage_1_RL_prep")
        

        stage1_parameters = f"""
            run_type = "staged_learning"
            device = "cuda:0"
            tb_logdir = "tb_stage1"
            json_out_config = "_stage1.json"

            [parameters]

            prior_file = "{args.prior}"
            agent_file = "{args.prior}"
            summary_csv_prefix = "{args.stage}"

            batch_size = 100

            use_checkpoint = true

            [learning_strategy]

            type = "dap"
            sigma = 128
            rate = 0.0001

            [[stage]]

            max_score = 1.0
            max_steps = 300

            chkpt_file = "RL_prep.chkpt"

            [stage.scoring]
            type = "geometric_mean"

            [[stage.scoring.component]]
            [stage.scoring.component.custom_alerts]

            [[stage.scoring.component.custom_alerts.endpoint]]
            name = "Alerts"

            params.smarts = [
                "[*;r{{8-17}}]",
                "[#8][#8]",
                "[#6;+]",
                "[#16][#16]",
                "[#7;!n][#7;!n]",
                "C#C",
                "C(=[O,S])[O,S]",
                "[#7;!n][C;!$(C(=[O,N])[N,O])][#7;!n]",
                "[#7;!n][C;!$(C(=[O,N])[N,O])][#8;!o]",
                "[#8;!o][C;!$(C(=[O,N])[N,O])][#8;!o]",
            ]

            [[stage.scoring.component]]
            [stage.scoring.component.QED]

            [[stage.scoring.component.QED.endpoint]]
            name = "QED"
            weight = 0.6


            [[stage.scoring.component]]
            [stage.scoring.component.NumAtomStereoCenters]

            [[stage.scoring.component.NumAtomStereoCenters.endpoint]]
            name = "Stereo"
            weight = 0.4

            transform.type = "left_step"
            transform.low = 0
            """
        stage1_config_filename = f"{args.stage}.toml"

        with open(stage1_config_filename, "w") as tf:
            tf.write(stage1_parameters)

    elif args.stage == 'TL':
        if not args.smiles_csv:
            raise ValueError("The --smiles_csv argument is required for the TL stage.")
        if not os.path.exists("Stage_2_TL"):
            os.mkdir("Stage_2_TL")
        shutil.copy(args.checkpoint, "Stage_2_TL/")
        shutil.copy(args.smiles_csv, "Stage_2_TL/")
        os.chdir("Stage_2_TL")
        print(f"Current working directory: {os.getcwd()}")

        # Read the CSV file and extract SMILES strings
        df = pd.read_csv(args.smiles_csv)
        if 'smiles' not in df.columns:
            raise ValueError("The input CSV must contain a 'smiles' column.")
        
        smiles_list = df['smiles'].dropna().tolist()
        print(f"Extracted {len(smiles_list)} SMILES strings from {args.smiles_csv}.")

        # Split smiles into training and validation sets (80% train, 20% validation, chosen arbitrarily will check back to see if this is good)
        rng = np.random.default_rng()
        smiles_array = np.array(smiles_list)
        rng.shuffle(smiles_array)
        smiles_list = smiles_array.tolist()

        train_size = int(0.8 * len(smiles_list))
        val_size = len(smiles_list) - train_size
        print(f" Training set size: {train_size}, Validation set size: {val_size}")

        train_smiles = smiles_list[:train_size]
        val_smiles = smiles_list[train_size:]
        with open ("train_smiles.smi", "w") as file:
            for smi in train_smiles:
                file.write(f"{smi}\n")
        with open ("val_smiles.smi", "w") as file:
            for smi in val_smiles:
                file.write(f"{smi}\n")
        # Generate TOML configuration for Transfer Learning
        stage2_parameters = f"""
            run_type = "transfer_learning"
            device = "cuda:0"
            tb_logdir = "tb_TL"


            [parameters]

            num_epochs = 50
            save_every_n_epochs = 2
            batch_size = 100
            sample_batch_size = 2000

            input_model_file = "{(str(args.checkpoint)).split('/')[-1]}"
            output_model_file = "TL_reinvent.model"
            smiles_file = "train_smiles.smi"
            validation_smiles_file = "val_smiles.smi"
            standardize_smiles = true
            randomize_smiles = true
            randomize_all_smiles = false
            internal_diversity = true
            """
    
        stage2_config_filename = f"{args.stage}.toml"

        with open(stage2_config_filename, "w") as tf:
            tf.write(stage2_parameters)

    elif args.stage == 'RL_gen':
        if not args.smiles_csv:
            raise ValueError("The --smiles_csv argument is required for the RLgen stage.")
        # Find best checkpoint
        os.chdir("Stage_2_TL")
        checkpoint_files = glob.glob("*.chkpt")
        with open ("TL.log", "r") as log:
            lines = log.readlines()
            best_checkpoint = None
            for line in lines:
                if "Best validation loss" in line:
                    best_checkpoint = line.split()[-1]
                    print(f"Best checkpoint found: {best_checkpoint}")
                    break
        for file in checkpoint_files:
            if file.split('.')[-2] == best_checkpoint:
                best_checkpoint_path = os.path.join(os.getcwd(), file)

                # Hardcode to test later epochs
                best_checkpoint_path = os.path.join(os.getcwd(), "TL_reinvent.model.40.chkpt")
                print(f"Best checkpoint path: {best_checkpoint_path}")
                break

        os.chdir("..")  # Move back to the main directory for RL_gen stage
        if not os.path.exists("Stage_3_RLgen"):
            os.mkdir("Stage_3_RLgen")
        shutil.copy(args.smiles_csv, "Stage_3_RLgen/")
        shutil.copy(best_checkpoint_path, "Stage_3_RLgen/")
        shutil.copy(args.prior, "Stage_3_RLgen/")
        os.chdir("Stage_3_RLgen")
        print(f"Current working directory: {os.getcwd()}")
        
        df = pd.read_csv(args.smiles_csv)
        if 'smiles' not in df.columns:
            raise ValueError("The input CSV must contain a 'smiles' column.")
        smiles_list = df['smiles'].dropna().tolist()
        print(f"Extracted {len(smiles_list)} SMILES strings from {args.smiles_csv}.")

        feats = []
        for smi in smiles_list:
            feats.append(molecule_features(smi))

        mol_weight = []
        slogp = []
        tpsa = []
        rot_bonds = []
        hbond_acceptors = []
        hbond_donors = []
        aromatic_rings = []

        for molecular_feature in feats:
            if molecular_feature is None:
                continue
            for key, value in molecular_feature.items():
                # I am a chef and this is my spaghetti :)
                print(f"{key}: {value}")
                if key == "MolecularWeight":
                    mol_weight.append(value)
                elif key == "SlogP":
                    slogp.append(value)
                elif key == "TPSA":
                    tpsa.append(value)
                elif key == "NumRotBond":
                    rot_bonds.append(value)
                elif key == "HBondAcceptors":
                    hbond_acceptors.append(value)
                elif key == "HBondDonors":
                    hbond_donors.append(value)
                elif key == "NumAromaticRings":
                    aromatic_rings.append(value)

        avg_mol_weight = sum(mol_weight) / len(mol_weight)
        avg_slogp = sum(slogp) / len(slogp)
        avg_tpsa = sum(tpsa) / len(tpsa)
        avg_rot_bonds = sum(rot_bonds) / len(rot_bonds)
        avg_hbond_acceptors = sum(hbond_acceptors) / len(hbond_acceptors)
        avg_hbond_donors = sum(hbond_donors) / len(hbond_donors)
        avg_aromatic_rings = sum(aromatic_rings) / len(aromatic_rings)

        avgs = [
            avg_mol_weight,
            avg_slogp,
            avg_tpsa,
            avg_rot_bonds,
            avg_hbond_acceptors,
            avg_hbond_donors,
            avg_aromatic_rings
        ]   

        print(f"Average Molecular Weight: {avg_mol_weight}")
        print(f"Average SlogP: {avg_slogp}")
        print(f"Average TPSA: {avg_tpsa}")
        print(f"Average Rotatable Bonds: {avg_rot_bonds}")
        print(f"Average Hydrogen Bond Acceptors: {avg_hbond_acceptors}")
        print(f"Average Hydrogen Bond Donors: {avg_hbond_donors}")
        print(f"Average Aromatic Rings: {avg_aromatic_rings}")

        config = {
            "run_type": "staged_learning",
            "device": "cuda:0",
            "tb_logdir": "tb_logs",
            "json_out_config": "RL_gen.json",

            "parameters": {
                "summary_csv_prefix": "RL_gen",
                "use_checkpoint": False,
                "purge_memories": False,

                # Base prior provides the original REINVENT chemistry
                "prior_file": args.prior,

                # TL-trained agent provides the GlpG inhibitor chemistry
                "agent_file": best_checkpoint_path,

                "batch_size": 512,
                "unique_sequences": True,
                "randomize_smiles": True,
                "tb_isim": False,
            },

            "learning_strategy": {
                "type": "dap",
                "sigma": 256,
                "rate": 0.0001,
            },

            "stage": build_curriculum_stages(avgs),
        }

        with open("RL_gen.toml", "w") as f:
            toml.dump(config, f)
     
        pass
    
main()