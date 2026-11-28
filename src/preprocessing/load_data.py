from pathlib import Path

import pandas as pd
import numpy as np
from src.preprocessing.constant import (
    FitBitFiles, 
    DemoFiles
)


def load_fitbit_data() -> pd.DataFrame:
    """
    Load both 2003-2004 and 2005-2006 Fitbit datasets and combine them into a single DataFrame.
    
    Note: SAS XPORT files can have floating-point precision errors where values that should be 0
    are read as very small numbers (e.g., 5.4e-79). We fix this by setting values below a 
    threshold to exactly 0.
    """
    df_2003_2004 = pd.read_sas(FitBitFiles.FILE_2003_2004, format='xport', encoding='utf-8')
    df_2005_2006 = pd.read_sas(FitBitFiles.FILE_2005_2006, format='xport', encoding='utf-8')
    combined_df = pd.concat([df_2003_2004, df_2005_2006], ignore_index=True)
    
    # Fix floating-point precision errors from SAS XPORT format
    # Set values smaller than 1e-10 to exactly 0
    numeric_cols = combined_df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        combined_df[col] = np.where(np.abs(combined_df[col]) < 1e-10, 0, combined_df[col])
    
    return combined_df

def load_demo_data() -> pd.DataFrame:
    """
    Load both 2003-2004 and 2005-2006 Demographic datasets and combine them into a single DataFrame.
    
    Note: SAS XPORT files can have floating-point precision errors where values that should be 0
    are read as very small numbers (e.g., 5.4e-79). We fix this by setting values below a 
    threshold to exactly 0.
    """
    df_2003_2004 = pd.read_sas(DemoFiles.FILE_2003_2004, format='xport', encoding='utf-8')
    df_2005_2006 = pd.read_sas(DemoFiles.FILE_2005_2006, format='xport', encoding='utf-8')
    combined_df = pd.concat([df_2003_2004, df_2005_2006], ignore_index=True)
    
    # Fix floating-point precision errors from SAS XPORT format
    numeric_cols = combined_df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        combined_df[col] = np.where(np.abs(combined_df[col]) < 1e-10, 0, combined_df[col])
    
    return combined_df


def load_nhanes_covariates(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw participant-level NHANES covariate CSV."""
    csv_path = Path(path) if path is not None else Path("data/raw/NHANES_filtered_final.csv")
    return pd.read_csv(csv_path, low_memory=False)
