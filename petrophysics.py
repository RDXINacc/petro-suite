import numpy as np
import pandas as pd
from scipy.stats import linregress


def run_petrophysical_engine(df: pd.DataFrame, present_logs: list, params: dict) -> tuple[pd.DataFrame, dict]:
    """
    Executes the full petrophysical workflow (Practicals 2 through 12)
    on any standardized well log DataFrame.
    """
    df = df.copy()
    results = {}

    rho_ma = params['rho_ma']
    rho_fl = params['rho_fl']
    dt_ma = params['dt_ma']
    dt_fl = params['dt_fl']
    a_val = params['a_archie']
    m_val = params['m_archie']
    n_val = params['n_archie']
    rw_input = params['rw_manual']
    rmf_val = params['rmf']
    rm_val = params['rm']
    bit_size = params['bit_size']
    vsh_cut = params['vsh_cutoff']
    phi_cut = params['phi_cutoff']
    sw_cut = params['sw_cutoff']

    # ------------------------------------------------------------------
    # 1. VOLUME OF SHALE (Vsh) - 6 Industry Models (Practical 3)
    # ------------------------------------------------------------------
    if 'GR' in present_logs:
        gr_clean = np.nanpercentile(df['GR'], 5)
        gr_shale = np.nanpercentile(df['GR'], 95)
        denom = (gr_shale - gr_clean) if (gr_shale - gr_clean) > 0 else 1.0
        df['IGR'] = np.clip((df['GR'] - gr_clean) / denom, 0.0, 1.0)
        df['VSH_Linear'] = df['IGR']
        df['VSH_Larionov_Tertiary'] = np.clip(0.083 * (2.0 ** (3.7 * df['IGR']) - 1.0), 0.0, 1.0)
        df['VSH_Larionov_Older'] = np.clip(0.33 * (2.0 ** (2.0 * df['IGR']) - 1.0), 0.0, 1.0)
        df['VSH_Clavier'] = np.clip(1.7 - np.sqrt(3.38 - (df['IGR'] + 0.7) ** 2), 0.0, 1.0)
        df['VSH_Steiber'] = np.clip(df['IGR'] / (3.0 - 2.0 * df['IGR']), 0.0, 1.0)
        df['VSH'] = df['VSH_Larionov_Older']
        results['gr_clean'] = gr_clean
        results['gr_shale'] = gr_shale
    else:
        df['IGR'] = 0.0
        df['VSH'] = 0.0

    # ------------------------------------------------------------------
    # 2A. DENSITY & NEUTRON POROSITIES (Practicals 4 & 5)
    # ------------------------------------------------------------------
    if 'RHOB' in present_logs:
        rhob_valid = df['RHOB'].where((df['RHOB'] >= 1.5) & (df['RHOB'] <= 3.0))
        df['PHID'] = np.clip((rho_ma - rhob_valid) / (rho_ma - rho_fl), 0.001, 0.60)
        rhob_sh = np.nanpercentile(rhob_valid, 90) if rhob_valid.notna().any() else 2.55
        phid_sh = np.clip((rho_ma - rhob_sh) / (rho_ma - rho_fl), 0.0, 0.50)
        df['PHID_corr'] = np.clip(df['PHID'] - df['VSH'] * phid_sh, 0.001, 0.60)

    if 'NPHI' in present_logs:
        nphi_valid = df['NPHI'].where((df['NPHI'] >= -0.05) & (df['NPHI'] <= 0.80))
        if np.nanmedian(nphi_valid) > 1.0:
            nphi_valid = nphi_valid / 100.0
        df['NPHI'] = nphi_valid
        nphi_sh = np.nanpercentile(nphi_valid, 90) if nphi_valid.notna().any() else 0.35
        df['NPHI_corr'] = np.clip(df['NPHI'] - df['VSH'] * nphi_sh, 0.001, 0.60)

    # ------------------------------------------------------------------
    # 2B. SONIC POROSITY (PHIS) & COMPRESSIONAL VELOCITY (VP) FALLBACK
    # Conversion: 1 ft = 0.3048 m -> Vp (m/s) = 304800 / DT -> Vp (km/s) = 304.8 / DT
    # ------------------------------------------------------------------
    has_vp = 'VP' in df.columns and df['VP'].notna().any()

    if 'DT' in present_logs:
        dt_raw = pd.to_numeric(df['DT'], errors='coerce')
        is_us_per_ft = dt_raw.median(skipna=True) < 200 if dt_raw.notna().any() else True

        if is_us_per_ft:
            dt_valid = dt_raw.where((dt_raw >= 30) & (dt_raw <= 250))
            dt_ma_use = dt_ma if dt_ma < 200 else 55.5
            dt_fl_use = dt_fl if dt_fl < 300 else 189.0
            df['PHIS'] = np.clip((dt_valid - dt_ma_use) / (dt_fl_use - dt_ma_use), 0.001, 0.60)
            vp_ms = 304800.0 / dt_valid
            vp_kms = 304.8 / dt_valid
        else:
            dt_valid = dt_raw.where((dt_raw >= 100) & (dt_raw <= 820))
            dt_ma_use = dt_ma if dt_ma >= 100 else 182.0
            dt_fl_use = dt_fl if dt_fl >= 300 else 620.0
            df['PHIS'] = np.clip((dt_valid - dt_ma_use) / (dt_fl_use - dt_ma_use), 0.001, 0.60)
            vp_ms = 1e6 / dt_valid
            vp_kms = 1000.0 / dt_valid

        if not has_vp:
            df['VP'] = vp_ms
            df['VP_KMS'] = vp_kms
            results['vp_source'] = 'Calculated from DT (304.8 / DT km/s; 304800 / DT m/s)'

    if has_vp:
        vp_existing = pd.to_numeric(df['VP'], errors='coerce')
        if vp_existing.median(skipna=True) < 20:
            df['VP_KMS'] = vp_existing
            df['VP'] = vp_existing * 1000.0
        else:
            df['VP'] = vp_existing
            df['VP_KMS'] = vp_existing / 1000.0
        results['vp_source'] = 'Direct VP curve from LAS'

    # ------------------------------------------------------------------
    # 2C. TOTAL & EFFECTIVE POROSITY (PHIT & PHIE)
    # ------------------------------------------------------------------
    if 'PHID' in df.columns and 'NPHI' in df.columns:
        df['PHIT'] = np.sqrt((df['PHID'] ** 2 + df['NPHI'] ** 2) / 2.0)
        df['PHIE'] = np.clip(np.sqrt((df['PHID_corr'] ** 2 + df['NPHI_corr'] ** 2) / 2.0), 0.001, 0.50)
    elif 'PHID' in df.columns:
        df['PHIT'] = df['PHID']
        df['PHIE'] = df['PHID_corr']
    elif 'NPHI' in df.columns:
        df['PHIT'] = df['NPHI']
        df['PHIE'] = df['NPHI_corr']
    elif 'PHIS' in df.columns:
        df['PHIT'] = df['PHIS']
        df['PHIE'] = np.clip(df['PHIS'] * (1.0 - df['VSH']), 0.001, 0.50)

    # ------------------------------------------------------------------
    # 3. PICKETT PLOT, Rwa & RATIO METHOD Rw ESTIMATION (Practical 6)
    # ------------------------------------------------------------------
    if 'RT' in present_logs and 'PHIE' in df.columns:
        rt_pos = df['RT'].where(df['RT'] > 0)
        phi_safe = np.clip(df['PHIE'], 0.01, 1.0)
        df['RWA'] = (rt_pos * (phi_safe ** m_val)) / a_val

        if 'NPHI' in df.columns and 'PHID' in df.columns:
            water_mask = (df['VSH'] <= vsh_cut) & (np.abs(df['NPHI'] - df['PHID']) <= 0.02) & rt_pos.notna()
        else:
            water_mask = (df['VSH'] <= vsh_cut) & rt_pos.notna()

        df['IS_WATER_CANDIDATE'] = water_mask
        results['rwa_min'] = float(np.nanmin(df['RWA'])) if df['RWA'].notna().any() else rw_input
        results['rwa_p10'] = float(np.nanpercentile(df['RWA'], 10)) if df['RWA'].notna().any() else rw_input

        w_df = df[water_mask & (df['PHIE'] > 0.01) & (df['RT'] > 0.1)]
        if len(w_df) >= 5:
            log_rt = np.log10(w_df['RT'].values)
            log_phi = np.log10(w_df['PHIE'].values)
            slope, intercept, r_val, _, _ = linregress(log_rt, log_phi)
            results['pickett_slope'] = slope
            results['pickett_r2'] = r_val ** 2
            results['rw_pickett'] = results['rwa_p10']
        else:
            results['pickett_slope'] = -1.0 / m_val
            results['pickett_r2'] = np.nan
            results['rw_pickett'] = results['rwa_p10']

        if 'RESS' in df.columns and df['RESS'].notna().any():
            ress_pos = df['RESS'].where(df['RESS'] > 0)
            df['RWA_RATIO'] = rmf_val * (rt_pos / ress_pos)
            results['rwa_ratio_p10'] = float(np.nanpercentile(df['RWA_RATIO'], 10))

    # ------------------------------------------------------------------
    # 4. ENVIRONMENTAL & INVASION CORRECTION (Practical 8)
    # ------------------------------------------------------------------
    if 'RT' in present_logs:
        rt_pos = df['RT'].where(df['RT'] > 0)
        if 'CALI' in present_logs:
            washout_ratio = np.clip(df['CALI'] / bit_size, 0.9, 2.0)
            bh_factor = 1.0 + 0.05 * (washout_ratio - 1.0) * (1.0 / max(rm_val, 0.01)) * 0.02
            bh_factor = np.clip(bh_factor, 0.95, 1.25)
        else:
            bh_factor = 1.0

        if 'RESM' in df.columns and 'RESS' in df.columns and df['RESM'].notna().any() and df['RESS'].notna().any():
            r_deep = rt_pos * bh_factor
            r_med = df['RESM'].where(df['RESM'] > 0) * bh_factor
            r_shal = df['RESS'].where(df['RESS'] > 0) * bh_factor
            df['RT_CORR'] = np.where(
                (r_deep > r_med) & (r_med > r_shal),
                np.clip(1.65 * r_deep - 0.65 * r_med, r_deep, r_deep * 1.5),
                r_deep
            )
        else:
            df['RT_CORR'] = rt_pos * bh_factor

    # ------------------------------------------------------------------
    # 5. ARCHIE WATER & FLUSHED-ZONE SATURATION (Sw & Sxo) (Practical 7)
    # ------------------------------------------------------------------
    if 'RT_CORR' in df.columns and 'PHIE' in df.columns:
        phi_safe = np.clip(df['PHIE'], 0.01, 1.0)
        rt_use = df['RT_CORR'].where(df['RT_CORR'] > 0)
        df['SW'] = np.clip(((a_val * rw_input) / ((phi_safe ** m_val) * rt_use)) ** (1.0 / n_val), 0.0, 1.0)
        df['SH'] = 1.0 - df['SW']

        rxo_col = 'RESS' if ('RESS' in df.columns and df['RESS'].notna().any()) else 'RT_CORR'
        rxo_use = df[rxo_col].where(df[rxo_col] > 0)
        df['SXO'] = np.clip(((a_val * rmf_val) / ((phi_safe ** m_val) * rxo_use)) ** (1.0 / n_val), 0.0, 1.0)
        df['MOVABLE_HC'] = np.clip(df['SXO'] - df['SW'], 0.0, 1.0)

    # ------------------------------------------------------------------
    # 6. LITHOLOGY & LITHO-FLUID CLASSIFICATION (Practical 9)
    # ------------------------------------------------------------------
    lith_wireline = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        if df['VSH'].iloc[i] > vsh_cut:
            lith_wireline[i] = 2
        elif ('PEF' in df.columns and pd.notna(df['PEF'].iloc[i]) and df['PEF'].iloc[i] > 3.5) or (
            'RHOB' in df.columns and 'NPHI' in df.columns and
            pd.notna(df['RHOB'].iloc[i]) and pd.notna(df['NPHI'].iloc[i]) and
            df['RHOB'].iloc[i] >= 2.62 and df['NPHI'].iloc[i] <= 0.12
        ):
            lith_wireline[i] = 1
        else:
            lith_wireline[i] = 0
    df['LITH_WIRELINE'] = lith_wireline

    if 'SW' in df.columns and 'PHIE' in df.columns:
        df['NET_PAY'] = (df['VSH'] <= vsh_cut) & (df['PHIE'] >= phi_cut) & (df['SW'] <= sw_cut)
        df['LITHO_FLUID'] = np.where(
            df['VSH'] > vsh_cut, 0,
            np.where(df['SW'] < sw_cut, 2, 1)
        )

    # ------------------------------------------------------------------
    # 7. SYNTHETIC SEISMOGRAM & ACOUSTIC IMPEDANCE (Practical 12)
    # ------------------------------------------------------------------
    if 'VP' in df.columns and 'RHOB' in df.columns and df['VP'].notna().any() and df['RHOB'].notna().any():
        vp_interp = pd.to_numeric(df['VP'], errors='coerce').interpolate(limit_direction='both')
        rhob_interp = pd.to_numeric(df['RHOB'], errors='coerce').interpolate(limit_direction='both')
        df['AI'] = vp_interp * (rhob_interp * 1000.0)
        ai_vals = df['AI'].to_numpy(dtype=float)
        rc = np.zeros_like(ai_vals)
        if len(ai_vals) > 1:
            ai_sum = ai_vals[1:] + ai_vals[:-1]
            safe_sum = np.where(ai_sum == 0.0, 1.0, ai_sum)
            rc[1:] = (ai_vals[1:] - ai_vals[:-1]) / safe_sum
        df['RC'] = rc
        wavelet = np.array([0.0, 1.0, 0.0, -1.0, 0.0], dtype=float)
        df['SYNTHETIC'] = np.convolve(rc, wavelet, mode='same') if len(rc) > 0 else rc

    return df, results