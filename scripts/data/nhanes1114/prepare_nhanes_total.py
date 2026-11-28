"""Build data/raw/NHANES_total_1114.csv, the 2011-2014 counterpart of data/raw/NHANES_total.csv.

One row per DEMO_G/DEMO_H participant (19,931 rows), with the same columns and coding as the
2003-2006 file. Raw NHANES codes (7/9/77/99/77777/99999) are kept. Derived variables:

    BPXSY, BPXDI    mean of BPXSY1-4 / BPXDI1-4, ignoring missing readings
    DRXT*           mean of the day-1 (DR1T*) and day-2 (DR2T*) dietary totals, ignoring missing days
    DXDTOBMD_mean   DXDTOBMD (2011-2014 DXX has no multiple imputation)
    HDD             LBDHDD
    INDHHINC        INDHHIN2 with codes 14 and 15 merged into 11 ($75,000 and over), as in 2003-2006
    mortality       public-use Linked Mortality File 2019; kept only when eligstat == 1

Not available in 2011-2014 and therefore dropped: LBXCRP, PAD020, PAD320, PAD200.
OSQ_G was not released, so OSQ010A/B/C are missing for 2011-2012.

Inputs (file names are matched case-insensitively), in data/raw/nhanes1114/ by default:
    DEMO, GHB, TCHOL, TRIGLY, HDL, ALB_CR, BIOPRO, CBC, ALQ, SMQ, CDQ, DIQ, KIQ_U, MCQ, OSQ,
    BMX, BPX, DXX, DR1TOT, DR2TOT   (suffix _G and _H, .XPT)
    NHANES_2011_2012_MORT_2019_PUBLIC.dat, NHANES_2013_2014_MORT_2019_PUBLIC.dat

Usage (from the repository root):
    python scripts/data/nhanes1114/prepare_nhanes_total.py
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

TOTAL_COLS = ["SEQN", "RIAGENDR", "RIDAGEYR", "INDHHINC", "LBXGH", "LBXCRP", "LBXTC", "HDD", "LBDLDL",
              "URXUMA", "URXUCR", "LBDSALSI", "LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBDSBUSI", "LBDSCASI",
              "LBXSC3SI", "LBXSGTSI", "LBDSGLSI", "LBDSIRSI", "LBDSPHSI", "LBDSTBSI", "LBDSTPSI", "LBDSTRSI",
              "LBDSUASI", "LBDSCRSI", "LBXSNASI", "LBXSKSI", "LBDSGBSI", "LBXWBCSI", "LBXLYPCT", "LBXMOPCT",
              "LBXNEPCT", "LBXEOPCT", "LBXBAPCT", "LBDLYMNO", "LBDMONO", "LBDNENO", "LBDEONO", "LBDBANO",
              "LBXRBCSI", "LBXHGB", "LBXHCT", "LBXMCHSI", "LBXRDW", "LBXPLTSI", "LBXMPSI", "DRXTKCAL",
              "DRXTPROT", "DRXTCARB", "DRXTTFAT", "DRXTSFAT", "DRXTMFAT", "DRXTPFAT", "DRXTCHOL", "DRXTFIBE",
              "DRXTVARA", "DRXTACAR", "DRXTBCAR", "DRXTVB1", "DRXTVB2", "DRXTNIAC", "DRXTVB6", "DRXTFOLA",
              "DRXTVB12", "DRXTVC", "DRXTATOC", "DRXTCALC", "DRXTPHOS", "DRXTMAGN", "DRXTIRON", "DRXTZINC",
              "DRXTCOPP", "DRXTPOTA", "ALQ101", "ALQ120U", "PAD020", "PAD320", "PAD200", "SMQ040", "SMQ020",
              "CDQ010", "DIQ010", "KIQ022", "MCQ010", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F",
              "MCQ160G", "MCQ160M", "MCQ170K", "MCQ170L", "MCQ180A", "MCQ220", "MCQ230A", "OSQ010A",
              "OSQ010B", "OSQ010C", "DXDTOBMD_mean", "BMXHT", "BMXWT", "BMXBMI", "BMXWAIST", "BPXSY", "BPXDI",
              "eligstat", "mortstat", "ucod_leading", "diabetes", "hyperten", "permth_int", "permth_exm"]
DROPPED = ["LBXCRP", "PAD020", "PAD320", "PAD200"]
OUT_COLS = [c for c in TOTAL_COLS if c not in DROPPED]

NUTR = ["KCAL", "PROT", "CARB", "TFAT", "SFAT", "MFAT", "PFAT", "CHOL", "FIBE", "VARA", "ACAR", "BCAR",
        "VB1", "VB2", "NIAC", "VB6", "FOLA", "VB12", "VC", "ATOC", "CALC", "PHOS", "MAGN", "IRON", "ZINC",
        "COPP", "POTA"]

# Variables copied directly; names are the same as in 2003-2006.
DIRECT = {
    "GHB": ["LBXGH"],
    "TCHOL": ["LBXTC"],
    "TRIGLY": ["LBDLDL"],
    "ALB_CR": ["URXUMA", "URXUCR"],
    "BIOPRO": ["LBDSALSI", "LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBDSBUSI", "LBDSCASI", "LBXSC3SI",
               "LBXSGTSI", "LBDSGLSI", "LBDSIRSI", "LBDSPHSI", "LBDSTBSI", "LBDSTPSI", "LBDSTRSI",
               "LBDSUASI", "LBDSCRSI", "LBXSNASI", "LBXSKSI", "LBDSGBSI"],
    "CBC": ["LBXWBCSI", "LBXLYPCT", "LBXMOPCT", "LBXNEPCT", "LBXEOPCT", "LBXBAPCT", "LBDLYMNO",
            "LBDMONO", "LBDNENO", "LBDEONO", "LBDBANO", "LBXRBCSI", "LBXHGB", "LBXHCT", "LBXMCHSI",
            "LBXRDW", "LBXPLTSI", "LBXMPSI"],
    "ALQ": ["ALQ101", "ALQ120U"],
    "SMQ": ["SMQ040", "SMQ020"],
    "CDQ": ["CDQ010"],
    "DIQ": ["DIQ010"],
    "KIQ_U": ["KIQ022"],
    "MCQ": ["MCQ010", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F", "MCQ160G", "MCQ160M",
            "MCQ170K", "MCQ170L", "MCQ180A", "MCQ220", "MCQ230A"],
    "OSQ": ["OSQ010A", "OSQ010B", "OSQ010C"],
    "BMX": ["BMXHT", "BMXWT", "BMXBMI", "BMXWAIST"],
}
CYCLES = [("2011-2012", "G", "NHANES_2011_2012_MORT_2019_PUBLIC.dat"),
          ("2013-2014", "H", "NHANES_2013_2014_MORT_2019_PUBLIC.dat")]
# Files not released by NHANES for that cycle.
NOT_RELEASED = {("OSQ", "G")}

MORT_COLS = {"SEQN": (1, 6), "eligstat": (15, 15), "mortstat": (16, 16), "ucod_leading": (17, 19),
             "diabetes": (20, 20), "hyperten": (21, 21), "permth_int": (43, 45), "permth_exm": (46, 48)}


def find(dirs, fname):
    hits = [p for d in dirs for p in glob.glob(os.path.join(d, "*"))
            if os.path.basename(p).upper() == fname.upper()]
    return hits[0] if hits else None


def read_xpt(path):
    df = pd.read_sas(path, format="xport", encoding="utf-8")
    df.columns = [c.upper() for c in df.columns]
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-30, 0.0)  # SAS zero can be read as ~5.4e-79
    df["SEQN"] = df["SEQN"].astype("int64")
    return df


def read_mort(path):
    m = pd.read_fwf(path, colspecs=[(a - 1, b) for a, b in MORT_COLS.values()], names=list(MORT_COLS),
                    dtype=str, header=None)
    for c in m.columns:
        m[c] = pd.to_numeric(m[c].str.strip(), errors="coerce")
    m["SEQN"] = m["SEQN"].astype("int64")
    return m


def build_cycle(dirs, cyc, sfx, mortname, missing):
    def get(name, cols):
        p = find(dirs, f"{name}_{sfx}.XPT")
        if p is None:
            if (name, sfx) not in NOT_RELEASED:
                missing.append(f"{name}_{sfx}.XPT")
            return None
        d = read_xpt(p)
        if not d["SEQN"].is_unique:
            sys.exit(f"[error] SEQN is not unique in {p}")
        lack = [c for c in cols if c not in d.columns]
        if lack:
            sys.exit(f"[error] {p} is missing variables {lack}")
        return d[["SEQN"] + cols]

    demo = get("DEMO", ["RIAGENDR", "RIDAGEYR", "INDHHIN2"])
    if demo is None:
        sys.exit(f"[error] DEMO_{sfx}.XPT not found")
    df = demo.copy()
    df["INDHHINC"] = df.pop("INDHHIN2").replace({14: 11, 15: 11})

    def add(d):
        nonlocal df
        if d is not None:
            df = df.merge(d, on="SEQN", how="left")

    for name, cols in DIRECT.items():
        add(get(name, cols))
    hdl = get("HDL", ["LBDHDD"])
    add(None if hdl is None else hdl.rename(columns={"LBDHDD": "HDD"}))

    d1 = get("DR1TOT", [f"DR1T{n}" for n in NUTR])
    d2 = get("DR2TOT", [f"DR2T{n}" for n in NUTR])
    if d1 is not None and d2 is not None:
        dr = d1.merge(d2, on="SEQN", how="outer")
        out = pd.DataFrame({"SEQN": dr["SEQN"]})
        for n in NUTR:
            out[f"DRXT{n}"] = dr[[f"DR1T{n}", f"DR2T{n}"]].mean(axis=1)
        add(out)

    dxx = get("DXX", ["DXDTOBMD"])
    add(None if dxx is None else dxx.rename(columns={"DXDTOBMD": "DXDTOBMD_mean"}))

    bpx = get("BPX", [f"BPXSY{i}" for i in range(1, 5)] + [f"BPXDI{i}" for i in range(1, 5)])
    if bpx is not None:
        bp = pd.DataFrame({"SEQN": bpx["SEQN"],
                           "BPXSY": bpx[[f"BPXSY{i}" for i in range(1, 5)]].mean(axis=1),
                           "BPXDI": bpx[[f"BPXDI{i}" for i in range(1, 5)]].mean(axis=1)})
        add(bp)

    mp = find(dirs, mortname)
    if mp is None:
        missing.append(mortname)
    else:
        m = read_mort(mp)
        m = m[m["eligstat"] == 1]  # same as NHANES_total.csv: eligible participants only
        add(m)

    for c in OUT_COLS:
        if c not in df.columns:
            df[c] = np.nan
    return df[OUT_COLS]


def main():
    ap = argparse.ArgumentParser(description="Build NHANES_total_1114.csv")
    ap.add_argument("--dir", action="append", default=None,
                    help="folder with the NHANES XPT and mortality files (repeatable)")
    ap.add_argument("--out", default=os.path.join("data", "raw"))
    a = ap.parse_args()
    dirs = a.dir or [os.path.join("data", "raw", "nhanes1114")]
    os.makedirs(a.out, exist_ok=True)
    missing, parts = [], []
    for cyc, sfx, mort in CYCLES:
        parts.append(build_cycle(dirs, cyc, sfx, mort, missing))
    df = pd.concat(parts, ignore_index=True).sort_values("SEQN", ignore_index=True)
    if not df["SEQN"].is_unique:
        sys.exit("[error] SEQN is not unique after stacking cycles")
    df.index = np.arange(1, len(df) + 1)  # leading row-number column, as in NHANES_total.csv
    out = os.path.join(a.out, "NHANES_total_1114.csv")
    df.to_csv(out, na_rep="NA", index_label="")
    print(f"Wrote {out}: {df.shape[0]} rows x {df.shape[1]} columns")
    if missing:
        print("Missing files (columns left as NA):", ", ".join(missing))


if __name__ == "__main__":
    main()
