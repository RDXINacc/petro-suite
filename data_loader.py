import io
import lasio
import numpy as np
import pandas as pd
import streamlit as st

# Comprehensive industry mnemonic alias dictionary
ALIAS_MAP = {
    'DEPTH': ['DEPT', 'DEPTH', 'MD', 'TDEP', 'TDEPTH'],
    'GR':    ['GR', 'GRD', 'GAPI', 'CGR', 'SGR', 'ECGR', 'HSGR'],
    'CALI':  ['CALI', 'CAL', 'HCAL', 'C1', 'CAL1', 'HD1'],
    'BS':    ['BS', 'BIT', 'BITS'],
    'RHOB':  ['RHOM', 'RHOB', 'RHOZ', 'RHO8', 'DENS', 'DEN', 'ZDEN'],
    'NPHI':  ['NEUT', 'NPHI', 'NPOR', 'TNPH', 'CNPH', 'APLC', 'FPLC', 'NPLS'],
    'RT':    ['RESD', 'RT', 'LLD', 'ILD', 'RLA5', 'AT90', 'RILD', 'RLLD', 'HRLD'],
    'RESM':  ['RESM', 'ILM', 'RLA3', 'AT30', 'AO30'],
    'RESS':  ['RESS', 'LLS', 'SFL', 'MSFL', 'RLA1', 'AT10', 'RXO8', 'RXO'],
    'DT':    ['DTCO', 'DT', 'AC', 'DTP', 'DTC', 'DTLN', 'DT24', 'DTCO_C'],
    'DTS':   ['DTSH', 'DTS', 'DTSM', 'DT4S', 'DTSM_C'],
    'PEF':   ['PEF', 'PE', 'PEFZ', 'PEFL']
}

CORE_REQUIRED_LOGS = ['GR', 'CALI', 'RHOB', 'NPHI', 'RT', 'DT']


@st.cache_data(show_spinner=False)
def parse_single_las(file_name: str, file_bytes: bytes):
    """Parses a single LAS file, replaces NULL sentinels, and standardizes curve mnemonics."""
    text = file_bytes.decode("utf-8", errors="ignore")
    las = lasio.read(io.StringIO(text))
    df = las.df().reset_index()

    # Replace file-specific NULL value with np.nan
    try:
        null_val = float(las.well.NULL.value)
        df = df.replace(null_val, np.nan)
    except Exception:
        df = df.replace(-999.25, np.nan)

    # Normalize column headers
    df.columns = [c.strip().upper() for c in df.columns]

    rename_dict = {}
    mapped_notes = []
    for std_name, aliases in ALIAS_MAP.items():
        for alias in aliases:
            if alias in df.columns:
                if std_name in df.columns and alias != std_name:
                    if df[std_name].isna().all():
                        df = df.drop(columns=[std_name])
                    else:
                        continue
                if alias != std_name:
                    rename_dict[alias] = std_name
                    mapped_notes.append(f"`{alias}` → **{std_name}**")
                break

    df = df.rename(columns=rename_dict)

    if 'DEPTH' not in df.columns:
        df = df.rename(columns={df.columns[0]: 'DEPTH'})

    df['DEPTH'] = pd.to_numeric(df['DEPTH'], errors='coerce')
    df = df.dropna(subset=['DEPTH']).sort_values('DEPTH', ascending=True).drop_duplicates('DEPTH')

    well_name = str(las.well.WELL.value).strip() if 'WELL' in las.well and las.well.WELL.value else file_name
    try:
        step_val = abs(float(las.well.STEP.value))
    except Exception:
        step_val = np.nan

    return df, well_name, step_val, mapped_notes


@st.cache_data(show_spinner=False)
def merge_las_files(files_payload: tuple):
    """Merges multiple LAS files along DEPTH and patches missing curves across runs."""
    merged_df = None
    all_mappings = {}
    well_names = []
    steps = []

    for fname, fbytes in files_payload:
        df_single, w_name, step_val, mappings = parse_single_las(fname, fbytes)
        well_names.append(w_name)
        all_mappings[fname] = mappings
        if not np.isnan(step_val) and step_val > 0:
            steps.append(step_val)

        if merged_df is None:
            merged_df = df_single
        else:
            merged_df = pd.merge(merged_df, df_single, on='DEPTH', how='outer', suffixes=('', '_dup'))
            for col in list(merged_df.columns):
                if col.endswith('_dup'):
                    base_col = col[:-4]
                    if base_col in merged_df.columns:
                        merged_df[base_col] = merged_df[base_col].combine_first(merged_df[col])
                    else:
                        merged_df[base_col] = merged_df[col]
                    merged_df = merged_df.drop(columns=[col])

    merged_df = merged_df.sort_values('DEPTH', ascending=True).reset_index(drop=True)
    primary_well = well_names[0] if well_names else "Unknown Well"
    step = steps[0] if steps else (
        float(np.nanmedian(np.diff(merged_df['DEPTH']))) if len(merged_df) > 1 else 0.1524
    )
    return merged_df, primary_well, step, all_mappings


def filter_depth_and_audit(raw_df: pd.DataFrame, top_depth: float, bot_depth: float):
    """Slices DataFrame safely (handles incremental & decremental inputs) and audits logs."""
    z_top = min(top_depth, bot_depth)
    z_bot = max(top_depth, bot_depth)

    df = raw_df[(raw_df['DEPTH'] >= z_top) & (raw_df['DEPTH'] <= z_bot)].copy()
    df = df.sort_values('DEPTH', ascending=True).reset_index(drop=True)

    present_logs = [c for c in CORE_REQUIRED_LOGS if c in df.columns and df[c].notna().any()]
    missing_logs = [c for c in CORE_REQUIRED_LOGS if c not in present_logs]

    if present_logs:
        df = df.dropna(subset=present_logs, how='all').reset_index(drop=True)

    return df, z_top, z_bot, present_logs, missing_logs