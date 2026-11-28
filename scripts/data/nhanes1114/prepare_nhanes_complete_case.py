"""Build data/raw/NHANES_1114.csv, the complete-case feature table for NHANES 2011-2014.

Columns follow the 2003-2006 complete-case table used for the covariate models (83 data columns),
minus the four variables that do not exist in 2011-2014 (PAD020, PAD320, PAD200, LBXCRP): 79 columns.
Rows: eligstat == 1 and no missing value in any of the 79 columns. Raw NHANES codes such as
7/9/77/99 are kept as values, not treated as missing.

Usage (from the repository root, after prepare_nhanes_total.py):
    python scripts/data/nhanes1114/prepare_nhanes_complete_case.py
"""
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = os.path.join(ROOT, "data", "raw")
COLS = ["SEQN", "RIDAGEYR", "RIAGENDR", "INDHHINC", "BMXBMI", "BMXWAIST", "BPXSY", "BPXDI", "DIQ010", "MCQ010"] \
    + ["DRXT" + n for n in ["KCAL", "PROT", "CARB", "TFAT", "SFAT", "MFAT", "PFAT", "CHOL", "FIBE", "VARA", "ACAR",
                            "BCAR", "VB1", "VB2", "NIAC", "VB6", "FOLA", "VB12", "VC", "ATOC", "CALC", "PHOS",
                            "MAGN", "IRON", "ZINC", "COPP", "POTA"]] \
    + ["LBXGH", "LBXTC", "URXUMA", "LBDSALSI", "LBXSATSI", "LBXSASSI", "LBDSBUSI", "LBDSCASI", "LBXSC3SI",
       "LBXSGTSI", "LBDSGLSI", "LBDSIRSI", "LBDSPHSI", "LBDSTBSI", "LBDSTPSI", "LBDSTRSI", "LBDSUASI", "LBDSCRSI",
       "LBXSNASI", "LBXSKSI", "LBDSGBSI", "LBXWBCSI", "LBXLYPCT", "LBXMOPCT", "LBXNEPCT", "LBXEOPCT", "LBXBAPCT",
       "LBDLYMNO", "LBDMONO", "LBDNENO", "LBDEONO", "LBDBANO", "LBXRBCSI", "LBXHGB", "LBXHCT", "LBXMCHSI",
       "LBXRDW", "LBXPLTSI", "LBXMPSI", "mortstat", "permth_int", "permth_exm"]

a = pd.read_csv(os.path.join(RAW, "NHANES_total_1114.csv"), index_col=0)
c = a.loc[a["eligstat"] == 1, COLS].dropna().reset_index(drop=True)
c.to_csv(os.path.join(RAW, "NHANES_1114.csv"), index=False)
print(c.shape)
