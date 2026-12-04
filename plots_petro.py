import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches


def plot_vsh_comparison(df, well_name, vsh_cutoff=0.40):
    """Practical 3: Multi-Model Shale Volume (Vsh) Comparison."""
    vsh_models = [c for c in ['VSH_Linear', 'VSH_Larionov_Tertiary', 'VSH_Larionov_Older', 'VSH_Clavier', 'VSH_Steiber'] if c in df.columns]
    if not vsh_models:
        return None

    fig, ax = plt.subplots(1, 2, figsize=(10, 8.5), sharey=True)
    fig.suptitle(f"{well_name} — Shale Volume (Vsh) Multi-Model Evaluation", fontsize=13, fontweight="bold", y=0.97)

    for a in ax:
        a.set_ylim(df['DEPTH'].max(), df['DEPTH'].min())
        a.grid(True, ls=":", alpha=0.6)
        a.xaxis.set_ticks_position("top")
        a.xaxis.set_label_position("top")

    if 'GR' in df.columns:
        ax[0].plot(df['GR'], df['DEPTH'], color="forestgreen", lw=1.0, label="GR")
        ax[0].set_xlim(0, max(150, np.nanpercentile(df['GR'], 99)))
        ax[0].set_xlabel("Gamma Ray (GAPI)", color="forestgreen", fontweight="bold")
        ax[0].set_ylabel("Depth (m)", fontweight="bold")

    colors = ['black', 'royalblue', 'firebrick', 'darkorange', 'purple']
    for col, c in zip(vsh_models, colors):
        ax[1].plot(df[col], df['DEPTH'], lw=1.0, color=c, label=col.replace('VSH_', ''))
    ax[1].axvline(vsh_cutoff, color="red", ls="--", lw=1.1, label=f"Cutoff ({vsh_cutoff})")
    ax[1].set_xlim(0, 1)
    ax[1].set_xlabel("Volume of Shale Vsh (v/v)", fontweight="bold")
    ax[1].legend(loc="lower right", fontsize=8)

    plt.subplots_adjust(top=0.87, wspace=0.14)
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig


def plot_porosity_suite(df, well_name, phi_cutoff=0.10):
    """Practical 4: 3-Porosity Overlay (PHID, NPHI, PHIS) & Total vs. Effective Porosity."""
    if 'PHIT' not in df.columns:
        return None

    fig, ax = plt.subplots(1, 3, figsize=(13, 9), sharey=True)
    fig.suptitle(f"{well_name} — Porosity Evaluation (3-Porosity Comparison & PHIT vs. PHIE)", fontsize=13, fontweight="bold", y=0.97)

    for a in ax:
        a.set_ylim(df['DEPTH'].max(), df['DEPTH'].min())
        a.grid(True, ls=":", alpha=0.6)
        a.xaxis.set_ticks_position("top")
        a.xaxis.set_label_position("top")

    # Track 1: GR Reference
    if 'GR' in df.columns:
        ax[0].plot(df['GR'], df['DEPTH'], color="forestgreen", lw=1.0)
        ax[0].set_xlim(0, 150)
        ax[0].set_xlabel("Gamma Ray (GAPI)", color="forestgreen", fontweight="bold")
    ax[0].set_ylabel("Depth (m)", fontweight="bold")

    # Track 2: Three Porosities (PHID, NPHI, PHIS)
    if 'PHID' in df.columns:
        ax[1].plot(df['PHID'], df['DEPTH'], color="firebrick", lw=1.1, label="Density (PHID)")
    if 'NPHI' in df.columns:
        ax[1].plot(df['NPHI'], df['DEPTH'], color="royalblue", lw=1.1, ls="--", label="Neutron (NPHI)")
    if 'PHIS' in df.columns and df['PHIS'].notna().any():
        ax[1].plot(df['PHIS'], df['DEPTH'], color="purple", lw=1.0, ls="-.", label="Sonic (PHIS)")
    ax[1].set_xlim(0.45, -0.05)
    ax[1].set_xlabel("Individual Porosities (v/v)", fontweight="bold")
    ax[1].legend(loc="lower left", fontsize=8)

    # Track 3: Total vs Effective Porosity
    ax[2].plot(df['PHIT'], df['DEPTH'], color="black", lw=1.2, label="Total (PHIT)")
    ax[2].plot(df['PHIE'], df['DEPTH'], color="royalblue", lw=1.2, label="Effective (PHIE)")
    ax[2].fill_betweenx(df['DEPTH'], df['PHIE'], df['PHIT'], color="darkgrey", alpha=0.5, label="Clay-Bound Pores")
    ax[2].fill_betweenx(df['DEPTH'], 0, df['PHIE'], color="deepskyblue", alpha=0.25, label="Effective Pores")
    ax[2].axvline(phi_cutoff, color="red", ls="--", lw=1.0, label=f"Cutoff ({phi_cutoff})")
    ax[2].set_xlim(0.45, 0)
    ax[2].set_xlabel("Total vs. Effective Porosity (v/v)", fontweight="bold")
    ax[2].legend(loc="lower left", fontsize=8)

    plt.subplots_adjust(top=0.87, wspace=0.14)
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig


def plot_nd_crossover_comparison(df, well_name):
    """Practical 5: Raw vs. Shale-Corrected Neutron-Density Porosity Overlay."""
    if not ({'PHID', 'NPHI', 'PHID_corr', 'NPHI_corr'}.issubset(df.columns)):
        return None

    fig, ax = plt.subplots(1, 3, figsize=(14, 9), sharey=True)
    fig.suptitle(f"{well_name} — Hydrocarbon Identification (Raw vs. Shale-Corrected N–D Crossover)", fontsize=13, fontweight="bold", y=0.97)

    for a in ax:
        a.set_ylim(df['DEPTH'].max(), df['DEPTH'].min())
        a.grid(True, ls=":", alpha=0.6)
        a.xaxis.set_ticks_position("top")
        a.xaxis.set_label_position("top")

    # Track 1: GR & RT
    if 'GR' in df.columns:
        ax[0].plot(df['GR'], df['DEPTH'], color="forestgreen", lw=1.0, label="GR")
        ax[0].set_xlim(0, 150)
        ax[0].set_xlabel("Gamma Ray (GAPI)", color="forestgreen", fontweight="bold")
    ax[0].set_ylabel("Depth (m)", fontweight="bold")

    # Track 2: Raw NPHI-PHID Crossover
    ax[1].plot(df['NPHI'], df['DEPTH'], color="navy", lw=1.1, label="Raw NPHI")
    ax[1].plot(df['PHID'], df['DEPTH'], color="saddlebrown", lw=1.1, label="Raw PHID")
    ax[1].fill_betweenx(df['DEPTH'], df['PHID'], df['NPHI'], where=(df['PHID'] >= df['NPHI']), facecolor="gold", alpha=0.6, label="Gas Crossover")
    ax[1].fill_betweenx(df['DEPTH'], df['PHID'], df['NPHI'], where=(df['PHID'] < df['NPHI']), facecolor="lightgray", alpha=0.45, label="Shale / Liquid")
    ax[1].set_xlim(0.45, -0.15)
    ax[1].set_xlabel("Option A: Raw N–D Overlay (v/v)", fontweight="bold")
    ax[1].legend(loc="lower left", fontsize=8)

    # Track 3: Shale-Corrected NPHI-PHID Crossover
    ax[2].plot(df['NPHI_corr'], df['DEPTH'], color="darkgreen", lw=1.1, label="Corr NPHI")
    ax[2].plot(df['PHID_corr'], df['DEPTH'], color="firebrick", lw=1.1, label="Corr PHID")
    ax[2].fill_betweenx(df['DEPTH'], df['PHID_corr'], df['NPHI_corr'], where=(df['PHID_corr'] >= df['NPHI_corr']), facecolor="gold", alpha=0.6, label="Gas Crossover")
    ax[2].fill_betweenx(df['DEPTH'], df['PHID_corr'], df['NPHI_corr'], where=(df['PHID_corr'] < df['NPHI_corr']), facecolor="lightgray", alpha=0.45, label="Shale / Liquid")
    ax[2].set_xlim(0.45, -0.15)
    ax[2].set_xlabel("Option B: Shale-Corrected N–D Overlay (v/v)", fontweight="bold")
    ax[2].legend(loc="lower left", fontsize=8)

    plt.subplots_adjust(top=0.87, wspace=0.14)
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig


def plot_pickett_and_rwa(df, well_name, params, petro_results):
    """Practical 6: Classical Pickett Plot & Apparent Water Resistivity (Rwa) Log."""
    if 'RWA' not in df.columns or 'PHIE' not in df.columns or 'RT' not in df.columns:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(f"{well_name} — Formation Water Resistivity (Rw) via Pickett Plot & Rwa", fontsize=13, fontweight="bold")

    # Subplot 1: Classical Pickett Plot (log10(Rt) vs log10(PHIE))
    valid = df[(df['RT'] > 0.1) & (df['PHIE'] > 0.01)].copy()
    sc = ax1.scatter(np.log10(valid['RT']), np.log10(valid['PHIE']), c=valid['VSH'], cmap='viridis_r', alpha=0.7, edgecolors='k', lw=0.2)
    plt.colorbar(sc, ax=ax1, label="Vsh (v/v)")

    w_pts = valid[valid['IS_WATER_CANDIDATE']]
    if not w_pts.empty:
        ax1.scatter(np.log10(w_pts['RT']), np.log10(w_pts['PHIE']), facecolors='none', edgecolors='red', s=55, lw=1.2, label="Water-Zone Candidates")

    # Theoretical Sw = 100%, 50%, 25% lines
    rt_grid = np.logspace(-1, 3, 100)
    rw_p = petro_results.get('rw_pickett', params['rw_manual'])
    a_v, m_v, n_v = params['a_archie'], params['m_archie'], params['n_archie']
    for sw_iso, ls, col in [(1.0, '-', 'blue'), (0.5, '--', 'orange'), (0.25, ':', 'red')]:
        phi_iso = ((a_v * rw_p) / (rt_grid * (sw_iso ** n_v))) ** (1.0 / m_v)
        ax1.plot(np.log10(rt_grid), np.log10(phi_iso), linestyle=ls, color=col, lw=1.4, label=f"Sw = {int(sw_iso*100)}% (Rw={rw_p:.3f})")

    ax1.set_xlim(-0.5, 3.0)
    ax1.set_ylim(-2.0, -0.3)
    ax1.set_xlabel("log10(True Resistivity RT) [ohm·m]", fontweight="bold")
    ax1.set_ylabel("log10(Effective Porosity PHIE) [v/v]", fontweight="bold")
    ax1.set_title("Classical Pickett Plot", fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="lower left", fontsize=8)

    # Subplot 2: Rwa vs Depth Log
    ax2.plot(df['RWA'], df['DEPTH'], color="navy", lw=1.0, label="Rwa (Archie)")
    if 'RWA_RATIO' in df.columns:
        ax2.plot(df['RWA_RATIO'], df['DEPTH'], color="darkorange", lw=0.9, ls="--", label="Rwa (Ratio Method)")
    ax2.axvline(petro_results.get('rwa_p10', params['rw_manual']), color="red", ls="--", lw=1.2, label=f"P10 Rwa = {petro_results.get('rwa_p10', 0):.4f} Ω·m")
    ax2.set_xscale("log")
    ax2.set_xlim(0.005, 50)
    ax2.set_ylim(df['DEPTH'].max(), df['DEPTH'].min())
    ax2.set_xlabel("Apparent Water Resistivity Rwa (ohm·m)", fontweight="bold")
    ax2.set_ylabel("Depth (m)", fontweight="bold")
    ax2.set_title("Rwa Depth Profile", fontweight="bold")
    ax2.grid(True, which="both", ls=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig


def plot_saturation_and_invasion(df, well_name, sw_cutoff=0.60):
    """Practicals 7 & 8: Invasion-Corrected Rt vs Raw Rt & Archie Sw/Sxo Volumetric Shading."""
    if 'SW' not in df.columns:
        return None

    fig, ax = plt.subplots(1, 2, figsize=(11, 9.5), sharey=True)
    fig.suptitle(f"{well_name} — Environmental Rt Correction & Archie Fluid Saturation (Sw & Sxo)", fontsize=13, fontweight="bold", y=0.97)

    for a in ax:
        a.set_ylim(df['DEPTH'].max(), df['DEPTH'].min())
        a.grid(True, which="both", ls=":", alpha=0.6)
        a.xaxis.set_ticks_position("top")
        a.xaxis.set_label_position("top")

    # Track 1: Raw RT vs Corrected RT
    ax[0].plot(df['RT'].where(df['RT'] > 0), df['DEPTH'], color="gray", lw=1.0, ls="--", label="Raw RT")
    ax[0].plot(df['RT_CORR'].where(df['RT_CORR'] > 0), df['DEPTH'], color="crimson", lw=1.2, label="Corrected RT_corr")
    ax[0].set_xscale("log")
    ax[0].set_xlim(0.2, 2000)
    ax[0].set_xlabel("Resistivity: Raw vs. Corrected (ohm·m)", color="crimson", fontweight="bold")
    ax[0].set_ylabel("Depth (m)", fontweight="bold")
    ax[0].legend(loc="lower left", fontsize=8.5)

    # Track 2: Sw & Sxo Volumetric Shading
    ax[1].plot(df['SW'], df['DEPTH'], color="green", lw=1.2, label="Water Sat (Sw)")
    ax[1].plot(df['SXO'], df['DEPTH'], color="red", lw=1.0, ls="--", label="Flushed Zone (Sxo)")
    ax[1].fill_betweenx(df['DEPTH'], df['SW'], 1.0, color="deepskyblue", alpha=0.35, label="Formation Water")
    ax[1].fill_betweenx(df['DEPTH'], df['SW'], df['SXO'], where=(df['SXO'] >= df['SW']), color="gold", alpha=0.5, label="Movable HC (Sxo - Sw)")
    ax[1].fill_betweenx(df['DEPTH'], df['SXO'], 1.0, where=(df['SXO'] >= df['SW']), color="orange", alpha=0.35, label="Residual HC (1 - Sxo)")
    ax[1].axvline(sw_cutoff, color="black", ls=":", lw=1.1, label=f"Sw Cutoff ({sw_cutoff})")
    ax[1].set_xlim(0.0, 1.0)
    ax[1].set_xlabel("Fluid Saturation (v/v)", color="darkgreen", fontweight="bold")
    ax[1].legend(loc="lower left", fontsize=8)

    plt.subplots_adjust(top=0.87, wspace=0.14)
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig


def plot_lithology_comparison(df, well_name):
    """Practical 9 & Case Study Part (ii): Wireline Lithology vs. Cutoff Litho-Fluid Track."""
    if 'LITH_WIRELINE' not in df.columns or 'LITHO_FLUID' not in df.columns:
        return None

    fig, ax = plt.subplots(1, 5, figsize=(15, 9.5), sharey=True, gridspec_kw={'width_ratios': [1, 1, 1, 0.75, 0.75], 'wspace': 0.14})
    fig.suptitle(f"{well_name} — Lithology & Cutoff Litho-Fluid Classification", fontsize=13, fontweight="bold", y=0.97)

    top_d, bot_d = df['DEPTH'].min(), df['DEPTH'].max()
    for a in ax:
        a.set_ylim(bot_d, top_d)
        a.grid(True, ls=":", alpha=0.6)
        a.xaxis.set_ticks_position("top")
        a.xaxis.set_label_position("top")

    if 'GR' in df.columns:
        ax[0].plot(df['GR'], df['DEPTH'], color="green", lw=1.0)
        ax[0].set_xlim(0, 150)
        ax[0].set_xlabel("GR (GAPI)", color="green", fontweight="bold")
    ax[0].set_ylabel("Depth (m)", fontweight="bold")

    if 'RT' in df.columns:
        ax[1].plot(df['RT'].where(df['RT'] > 0), df['DEPTH'], color="red", lw=1.0)
        ax[1].set_xscale("log")
        ax[1].set_xlim(0.2, 2000)
        ax[1].set_xlabel("RT (ohm·m)", color="red", fontweight="bold")

    if 'PHID' in df.columns and 'NPHI' in df.columns:
        ax[2].plot(df['PHID'], df['DEPTH'], color="firebrick", lw=1.0, label="PHID")
        ax[2].plot(df['NPHI'], df['DEPTH'], color="blue", lw=1.0, ls="--", label="NPHI")
        ax[2].set_xlim(0.45, -0.15)
        ax[2].set_xlabel("PHID / NPHI (v/v)", fontweight="bold")
        ax[2].legend(loc="lower left", fontsize=8)

    # Track 4: Wireline Lithology (Sandstone / Limestone / Shale)
    cmap_w = mcolors.ListedColormap(['#FFD700', '#20B2AA', '#8B7355'])
    ax[3].imshow(df['LITH_WIRELINE'].values.reshape(-1, 1), cmap=cmap_w, aspect='auto', extent=[0, 1, bot_d, top_d], vmin=0, vmax=2, interpolation='nearest')
    ax[3].set_xticks([])
    ax[3].set_xlabel("Matrix Lithology", fontweight="bold")
    ax[3].legend(handles=[
        mpatches.Patch(color='#FFD700', label='Sandstone'),
        mpatches.Patch(color='#20B2AA', label='Carbonate'),
        mpatches.Patch(color='#8B7355', label='Shale')
    ], loc="lower center", fontsize=7.5)

    # Track 5: Cutoff Litho-Fluid (Shale / Brine Sand / HC Pay Sand)
    cmap_lf = mcolors.ListedColormap(['#7f7f7f', '#1f77b4', '#2ca02c'])
    ax[4].imshow(df['LITHO_FLUID'].values.reshape(-1, 1), cmap=cmap_lf, aspect='auto', extent=[0, 1, bot_d, top_d], vmin=0, vmax=2, interpolation='nearest')
    ax[4].set_xticks([])
    ax[4].set_xlabel("Cutoff Fluid Flag", fontweight="bold")
    ax[4].legend(handles=[
        mpatches.Patch(color='#7f7f7f', label='Shale'),
        mpatches.Patch(color='#1f77b4', label='Brine Sand'),
        mpatches.Patch(color='#2ca02c', label='HC Pay Sand')
    ], loc="lower center", fontsize=7.5)

    plt.subplots_adjust(top=0.87)
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig