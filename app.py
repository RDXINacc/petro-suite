import io
import numpy as np
import pandas as pd
import streamlit as st

from data_loader import merge_las_files, filter_depth_and_audit
from petrophysics import run_petrophysical_engine
from plots_qc_combo import plot_triple_combo, plot_log_qc_tracks, plot_qc_histograms
from plots_petro import (
    plot_vsh_comparison,
    plot_porosity_suite,
    plot_nd_crossover_comparison,
    plot_pickett_and_rwa,
    plot_saturation_and_invasion,
    plot_lithology_comparison,
)
from plots_advanced import plot_crossplots, plot_synthetic_seismogram

# ==============================================================================
# 1. PAGE CONFIG & TECHNICAL GEOSCIENCE STYLING (CUSTOM FONTS & CSS)
# ==============================================================================
st.set_page_config(
    page_title="PETRO-SUITE | Well Log Evaluation Engine",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif;
    letter-spacing: -0.02em;
    color: #38bdf8;
}

code, pre, [data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace !important;
}

[data-testid="stMetric"] {
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-left: 4px solid #38bdf8;
    padding: 12px 16px;
    border-radius: 6px;
}

[data-testid="stMetricLabel"] {
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    font-weight: 600;
    background-color: #0f172a;
    border-radius: 6px 6px 0 0;
    padding: 8px 16px;
    border: 1px solid #1e293b;
}

.stTabs [aria-selected="true"] {
    background-color: #1e293b !important;
    border-bottom: 2px solid #38bdf8 !important;
    color: #38bdf8 !important;
}
</style>
""", unsafe_allow_html=True)


def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    return buf


# ==============================================================================
# 2. HEADER BANNER
# ==============================================================================
st.title("🛢️ PETRO-SUITE // Subsurface Well Log Evaluation Engine")
st.caption("MULTI-LAS INGESTION • AUTOMATED MNEMONIC STANDARDIZATION • FULL PETROPHYSICAL & SEISMIC MODELING")
# Author Credit Banner (under main header)
st.markdown(
    """
    <div style="background-color:#0f172a;border:1px solid #1e293b;border-left:4px solid #38bdf8;
                padding:8px 14px;border-radius:6px;margin-bottom:12px;font-size:0.9rem;">
        <strong>Built by:</strong> Rajdeep Das &nbsp;|&nbsp;
        <strong>GitHub:</strong> <a href="https://github.com/RDXINacc" target="_blank" style="color:#38bdf8;text-decoration:none;">github.com/RDXINacc</a>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 3. SIDEBAR: FILE UPLOAD & BATCHED PARAMETER FORM WITH "RUN ANALYSIS" BUTTON
# ==============================================================================
st.sidebar.header("1. Multi-LAS Ingestion")
uploaded_files = st.sidebar.file_uploader(
    "Upload one or more .LAS files",
    type=["las", "LAS"],
    accept_multiple_files=True
)

if not uploaded_files:
    st.session_state.pop("analysis_triggered", None)
    st.info("👈 Upload one or more `.las` files in the left control panel to initialize the well log scanner.")
    st.stop()

files_payload = tuple((f.name, f.getvalue()) for f in uploaded_files)
file_sig = tuple(f.name for f in uploaded_files)

if st.session_state.get("last_files") != file_sig:
    st.session_state["last_files"] = file_sig
    st.session_state["analysis_triggered"] = False

with st.spinner("Scanning LAS headers, mapping mnemonics, and merging depth tracks..."):
    raw_df, well_name, step_size, mapping_summary = merge_las_files(files_payload)

min_avail = float(raw_df['DEPTH'].min())
max_avail = float(raw_df['DEPTH'].max())

# Batched Form: Edits do NOT trigger auto-reruns until you click the bottom-left button
with st.sidebar.form(key="petro_control_form"):
    st.header("2. Target Depth Interval")
    c_d1, c_d2 = st.columns(2)
    top_input = c_d1.number_input("Top Depth (m)", value=min_avail, format="%.2f")
    bot_input = c_d2.number_input("Bottom Depth (m)", value=max_avail, format="%.2f")

    st.header("3. Matrix, Fluid & Mud Constants")
    formation_name = st.text_input("Formation / Zone Name", value="Target Reservoir")
    bit_size = st.number_input("Drill Bit Size (in)", value=8.5, step=0.25)
    rho_ma = st.number_input("Matrix Density ρ_ma (g/cc)", value=2.65, step=0.01)
    rho_fl = st.number_input("Fluid Density ρ_fl (g/cc)", value=1.00, step=0.05)
    dt_ma = st.number_input("Matrix Sonic Δt_ma (us/ft)", value=55.5, step=0.5)
    dt_fl = st.number_input("Fluid Sonic Δt_fl (us/ft)", value=189.0, step=1.0)
    a_archie = st.number_input("Tortuosity Factor (a)", value=0.81, step=0.01)
    m_archie = st.number_input("Cementation Exponent (m)", value=2.00, step=0.1)
    n_archie = st.number_input("Saturation Exponent (n)", value=2.00, step=0.1)
    rw_manual = st.number_input("Formation Water Rw (ohm·m)", value=0.0300, format="%.4f")
    rmf = st.number_input("Mud Filtrate Rmf (ohm·m)", value=0.0500, format="%.4f")
    rm = st.number_input("Drilling Mud Rm (ohm·m)", value=0.0500, format="%.4f")

    st.header("4. Net Pay Cutoffs")
    vsh_cutoff = st.slider("Max Shale Volume (Vsh)", 0.10, 0.70, 0.40, 0.05)
    phi_cutoff = st.slider("Min Effective Porosity (PHIE)", 0.02, 0.25, 0.10, 0.01)
    sw_cutoff = st.slider("Max Water Saturation (Sw)", 0.30, 0.90, 0.60, 0.05)

    st.markdown("---")
    run_clicked = st.form_submit_button(
        label="▶ Run Petrophysical Analysis",
        type="primary",
        use_container_width=True
    )

if run_clicked:
    st.session_state["analysis_triggered"] = True

if not st.session_state.get("analysis_triggered", False):
    st.success(f"✅ Loaded **{len(uploaded_files)}** LAS file(s) for well **`{well_name}`** | Available Depth Range: **`{min_avail:.2f} m` – `{max_avail:.2f} m`**.")
    st.info("👈 Set your Top/Bottom depths, matrix constants, and net pay cutoffs in the left sidebar, then click **▶ Run Petrophysical Analysis** at the bottom left.")
    st.stop()

# ==============================================================================
# 4. EXECUTE DEPTH SLICING, LOG AUDIT & PETROPHYSICAL CALCULATIONS
# ==============================================================================
df, z_top, z_bot, present_logs, missing_logs = filter_depth_and_audit(raw_df, top_input, bot_input)

if df.empty:
    st.error(f"⚠️ No valid samples found between {z_top:.2f} m and {z_bot:.2f} m (Available: {min_avail:.2f} m – {max_avail:.2f} m).")
    st.stop()

params = {
    'bit_size': bit_size, 'rho_ma': rho_ma, 'rho_fl': rho_fl,
    'dt_ma': dt_ma, 'dt_fl': dt_fl, 'a_archie': a_archie,
    'm_archie': m_archie, 'n_archie': n_archie, 'rw_manual': rw_manual,
    'rmf': rmf, 'rm': rm, 'vsh_cutoff': vsh_cutoff,
    'phi_cutoff': phi_cutoff, 'sw_cutoff': sw_cutoff
}

engine_out = run_petrophysical_engine(df, present_logs, params)
if engine_out is None:
    st.error("⚠️ `run_petrophysical_engine` returned `None`. Check `petrophysics.py` to ensure `return df, results` is at the end of the function.")
    st.stop()
df, petro_results = engine_out

# ==============================================================================
# 5. WELL SUMMARY & MISSING LOG DIAGNOSTICS
# ==============================================================================
st.header(f"📋 Well Audit & Curve Diagnostics // {well_name}")

min_d = int(round(df['DEPTH'].min()))
max_d = int(round(df['DEPTH'].max()))
gross_d = int(round(df['DEPTH'].max() - df['DEPTH'].min()))

m1, m2, m3, m4 = st.columns([1, 1.8, 1.1, 1])
m1.metric("Files Merged", len(uploaded_files))
m2.metric("Depth Interval (m)", f"{min_d} – {max_d}")
m3.metric("Gross Thickness", f"{gross_d} m")
m4.metric("Valid Samples", len(df))

if missing_logs:
    st.warning(
        f"⚠️ **Missing Core Curves Detected:** `{', '.join(missing_logs)}` are missing or 100% null in this depth window. "
        f"Tracks requiring those curves will safely adapt or skip. Upload additional LAS runs if available."
    )
else:
    st.success("✅ **All Core Required Curves Verified:** `GR, CALI, RHOB, NPHI, RT, DT` are present and valid.")

with st.expander("🔍 Inspect Mnemonic Renaming Log & Active Columns"):
    for fname, maps in mapping_summary.items():
        st.markdown(f"**{fname}:** " + (" | ".join(maps) if maps else "Standard mnemonics already present."))
    st.code(", ".join(df.columns), language="text")

# ==============================================================================
# 6. TABBED VISUALIZATION & ANALYSIS SUITE (ALL NOTEBOOK PLOTS INCLUDED)
# ==============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Triple Combo & QC",
    "2. Vsh & Porosity",
    "3. N-D Overlay & Pickett Rw",
    "4. Saturation & Lithology",
    "5. Cross-Plots & Synthetic",
    "6. Net Pay & Data Export"
])

# --- TAB 1: TRIPLE COMBO & LOG QC ---
with tab1:
    st.subheader("1A. Industry-Standard Triple Combo Composite Log")
    fig_tc = plot_triple_combo(df, well_name, formation_name, bit_size)
    st.pyplot(fig_tc)
    st.download_button("📥 Download Triple Combo (PNG)", fig_to_bytes(fig_tc), f"{well_name}_Triple_Combo.png", "image/png")

    st.markdown("---")
    st.subheader("1B. Log Quality Control (Logging Head, Tail, Tool Pickups & Threshold Spikes)")
    fig_qc = plot_log_qc_tracks(df, well_name)
    if fig_qc:
        st.pyplot(fig_qc)
        st.download_button("📥 Download Log QC Track Plot (PNG)", fig_to_bytes(fig_qc), f"{well_name}_Log_QC_Tracks.png", "image/png")

    st.markdown("---")
    st.subheader("1C. Log Distributions & IQR Outlier Fence Bounds")
    fig_hist = plot_qc_histograms(df, present_logs)
    if fig_hist:
        st.pyplot(fig_hist)
        st.download_button("📥 Download QC Histograms (PNG)", fig_to_bytes(fig_hist), f"{well_name}_QC_Histograms.png", "image/png")

# --- TAB 2: VSH & POROSITY ---
with tab2:
    st.subheader("2A. Multi-Model Volume of Shale (Vsh) Comparison")
    fig_vsh = plot_vsh_comparison(df, well_name, vsh_cutoff)
    if fig_vsh:
        st.pyplot(fig_vsh)
        st.download_button("📥 Download Vsh Models Chart (PNG)", fig_to_bytes(fig_vsh), f"{well_name}_Vsh_Models.png", "image/png")
    else:
        st.info("ℹ️ Requires Gamma Ray (GR) log.")

    st.markdown("---")
    st.subheader("2B. 3-Porosity Overlay (PHID, NPHI, PHIS) & Total vs. Effective Porosity")
    fig_poro = plot_porosity_suite(df, well_name, phi_cutoff)
    if fig_poro:
        st.pyplot(fig_poro)
        st.download_button("📥 Download Porosity Suite (PNG)", fig_to_bytes(fig_poro), f"{well_name}_Porosity_Suite.png", "image/png")
    else:
        st.info("ℹ️ Requires at least one porosity log (RHOB, NPHI, or DT).")

# --- TAB 3: N-D OVERLAY & PICKETT Rw ---
with tab3:
    st.subheader("3A. Hydrocarbon Identification: Raw vs. Shale-Corrected N–D Crossover")
    fig_nd = plot_nd_crossover_comparison(df, well_name)
    if fig_nd:
        st.pyplot(fig_nd)
        st.download_button("📥 Download N-D Crossover Comparison (PNG)", fig_to_bytes(fig_nd), f"{well_name}_ND_Crossover.png", "image/png")
    else:
        st.info("ℹ️ Requires both RHOB and NPHI logs.")

    st.markdown("---")
    st.subheader("3B. Formation Water Resistivity (Rw): Classical Pickett Plot & Rwa Profile")
    if 'rwa_min' in petro_results:
        c_rw1, c_rw2, c_rw3 = st.columns(3)
        c_rw1.metric("Minimum Rwa", f"{petro_results['rwa_min']:.4f} Ω·m")
        c_rw2.metric("10th Percentile Rwa (P10)", f"{petro_results['rwa_p10']:.4f} Ω·m")
        c_rw3.metric("Ratio Method P10 Rwa", f"{petro_results.get('rwa_ratio_p10', np.nan):.4f} Ω·m" if 'rwa_ratio_p10' in petro_results else "N/A")

    fig_pickett = plot_pickett_and_rwa(df, well_name, params, petro_results)
    if fig_pickett:
        st.pyplot(fig_pickett)
        st.download_button("📥 Download Pickett Plot & Rwa (PNG)", fig_to_bytes(fig_pickett), f"{well_name}_Pickett_Rwa.png", "image/png")
    else:
        st.info("ℹ️ Requires RT and Porosity logs.")

# --- TAB 4: SATURATION & LITHOLOGY ---
with tab4:
    st.subheader("4A. Invasion-Corrected Rt & Archie Fluid Saturation (Sw & Sxo)")
    fig_sat = plot_saturation_and_invasion(df, well_name, sw_cutoff)
    if fig_sat:
        st.pyplot(fig_sat)
        st.download_button("📥 Download Saturation & Invasion Chart (PNG)", fig_to_bytes(fig_sat), f"{well_name}_Saturation_Invasion.png", "image/png")
    else:
        st.info("ℹ️ Requires RT and Porosity logs.")

    st.markdown("---")
    st.subheader("4B. Matrix Lithology vs. Cutoff Litho-Fluid Classification")
    fig_lith = plot_lithology_comparison(df, well_name)
    if fig_lith:
        st.pyplot(fig_lith)
        st.download_button("📥 Download Lithology Classification (PNG)", fig_to_bytes(fig_lith), f"{well_name}_Lithology_Classification.png", "image/png")

# --- TAB 5: CROSS-PLOTS & SYNTHETIC SEISMOGRAM ---
with tab5:
    st.subheader("5A. Porosity vs. Vp (Color-Coded by Vsh & Sw) & Neutron–Density Cross-Plots")
    fig_cp = plot_crossplots(df, well_name)
    if fig_cp:
        st.pyplot(fig_cp)
        st.download_button("📥 Download Cross-Plots (PNG)", fig_to_bytes(fig_cp), f"{well_name}_Crossplots.png", "image/png")
    else:
        st.info("ℹ️ Requires Sonic (DT) and/or Density-Neutron logs.")

    st.markdown("---")
    st.subheader("5B. Acoustic Impedance (Z), Reflection Coefficient (Rc) & Synthetic Seismogram")
    fig_syn = plot_synthetic_seismogram(df, well_name)
    if fig_syn:
        st.pyplot(fig_syn)
        st.download_button("📥 Download Synthetic Seismogram (PNG)", fig_to_bytes(fig_syn), f"{well_name}_Synthetic_Seismogram.png", "image/png")
    else:
        st.info("ℹ️ Synthetic seismogram requires both Sonic (DT) and Bulk Density (RHOB) logs.")

# --- TAB 6: NET PAY & STATISTICAL SUMMARY ---
with tab6:
    st.subheader("6A. Net Hydrocarbon Pay Summary")
    if 'NET_PAY' in df.columns:
        pay_df = df[df['NET_PAY']]
        gross_thick = df['DEPTH'].max() - df['DEPTH'].min()
        net_pay_thick = len(pay_df) * step_size
        ntg = (net_pay_thick / gross_thick * 100.0) if gross_thick > 0 else 0.0

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Net Hydrocarbon Pay", f"{net_pay_thick:.2f} m")
        p2.metric("Net-to-Gross (NTG)", f"{ntg:.1f}%")
        p3.metric("Avg Pay PHIE", f"{pay_df['PHIE'].mean()*100:.1f}%" if not pay_df.empty else "0.0%")
        p4.metric("Avg Pay Sw", f"{pay_df['SW'].mean()*100:.1f}%" if not pay_df.empty else "N/A")

        if not pay_df.empty:
            st.markdown("**Hydrocarbon Pay Zone Statistics (`Vsh ≤ cutoff`, `PHIE ≥ cutoff`, `Sw ≤ cutoff`)**")
            pay_cols = [c for c in ['GR', 'RHOB', 'NPHI', 'RT', 'RT_CORR', 'DT', 'VSH', 'PHIE', 'SW', 'SXO'] if c in pay_df.columns]
            st.dataframe(pay_df[pay_cols].describe().T.style.format("{:.3f}"), use_container_width=True)
        else:
            st.warning("No intervals satisfied all Net Pay cutoffs in this depth window.")

    st.subheader("6B. Full Evaluated Interval Statistics")
    stat_cols = [c for c in ['GR', 'CALI', 'RHOB', 'NPHI', 'RT', 'RT_CORR', 'DT', 'VP', 'VSH', 'PHIT', 'PHIE', 'SW', 'SXO'] if c in df.columns]
    st.dataframe(df[stat_cols].describe().T.style.format("{:.3f}"), use_container_width=True)

    st.download_button(
        label="📥 Download Complete Computed Petrophysical Log Table (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"{well_name}_Full_Petrophysical_Results.csv",
        mime="text/csv"
    )

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#94a3b8;font-size:0.85rem;'>"
    "Developed by <strong>Rajdeep Das</strong> • "
    "<a href='https://github.com/RDXINacc' target='_blank' style='color:#38bdf8;'>https://github.com/RDXINacc</a>"
    "</div>",
    unsafe_allow_html=True,
)