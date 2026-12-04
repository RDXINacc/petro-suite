import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


def _format_top_axis(twin_ax, offset=0, color="black"):
    twin_ax.xaxis.set_ticks_position("top")
    twin_ax.xaxis.set_label_position("top")
    twin_ax.spines["top"].set_position(("outward", offset))
    twin_ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False, top=True, labeltop=True, colors=color)


def plot_triple_combo(df, well_name, formation_name, bit_size=8.5):
    """Practical 1: Industry-Standard 3-Track Triple Combo Log."""
    fig, ax = plt.subplots(1, 3, figsize=(14, 9.5), sharey=True)
    fig.suptitle(
        f"{well_name} — TRIPLE COMBO LOG ({formation_name}: {df['DEPTH'].min():.1f}–{df['DEPTH'].max():.1f} m)",
        fontsize=13, fontweight="bold", y=0.98
    )

    for a in ax:
        a.set_ylim(df['DEPTH'].max(), df['DEPTH'].min())
        a.yaxis.grid(True, linestyle=":", linewidth=0.5)
        a.get_xaxis().set_visible(False)

    # Track 1: GR & CALI vs Bit Size
    if 'GR' in df.columns and df['GR'].notna().any():
        ax1 = ax[0].twiny()
        ax1.plot(df['GR'], df['DEPTH'], color="green", lw=0.9)
        ax1.set_xlabel("Gamma Ray (GAPI)", color="green", fontsize=9, fontweight="bold")
        ax1.set_xlim(0, max(150, np.nanpercentile(df['GR'], 99)))
        _format_top_axis(ax1, 0, "green")

    if 'CALI' in df.columns and df['CALI'].notna().any():
        ax1_c = ax[0].twiny()
        ax1_c.plot(df['CALI'], df['DEPTH'], color="black", lw=0.8)
        ax1_c.axvline(x=bit_size, color="grey", linestyle="--", lw=0.9)
        ax1_c.set_xlabel(f"Caliper (in) | BS={bit_size}\"", color="black", fontsize=9)
        ax1_c.set_xlim(6, 16)
        _format_top_axis(ax1_c, 35, "black")

    # Track 2: Resistivity
    if 'RT' in df.columns and df['RT'].notna().any():
        ax2 = ax[1].twiny()
        ax2.plot(df['RT'].where(df['RT'] > 0), df['DEPTH'], color="red", lw=0.9, label="RT")
        if 'RESM' in df.columns and df['RESM'].notna().any():
            ax2.plot(df['RESM'].where(df['RESM'] > 0), df['DEPTH'], color="darkorange", lw=0.7, ls="--", label="RESM")
        ax2.set_xscale("log")
        ax2.set_xlim(0.2, 2000)
        ax2.set_xlabel("True Resistivity RT (ohm·m)", color="red", fontsize=9, fontweight="bold")
        ax2.grid(True, which="both", linestyle=":", lw=0.5)
        _format_top_axis(ax2, 0, "red")

    # Track 3: Density & Neutron Porosity
    if 'RHOB' in df.columns and df['RHOB'].notna().any():
        ax3 = ax[2].twiny()
        ax3.plot(df['RHOB'], df['DEPTH'], color="red", lw=0.9)
        ax3.set_xlim(1.95, 2.95)
        ax3.set_xlabel("Bulk Density RHOB (g/cc)", color="red", fontsize=9, fontweight="bold")
        _format_top_axis(ax3, 0, "red")

    if 'NPHI' in df.columns and df['NPHI'].notna().any():
        ax3_n = ax[2].twiny()
        ax3_n.plot(df['NPHI'], df['DEPTH'], color="blue", lw=0.9, ls="--")
        ax3_n.set_xlim(0.45, -0.15)
        ax3_n.set_xlabel("Neutron Porosity NPHI (v/v)", color="blue", fontsize=9, fontweight="bold")
        _format_top_axis(ax3_n, 35, "blue")

    ax[0].set_ylabel("Depth (m)", fontsize=10, fontweight="bold")
    plt.subplots_adjust(top=0.82, bottom=0.05, wspace=0.12)
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig


def plot_log_qc_tracks(df, well_name):
    """Practical 2: 4-Track Log QC (Logging Head, Tail, Tool Pickups/Flat Lines & Threshold Spikes)."""
    candidate_tracks = [
        ('GR', 'GR (API)', '#0072B2', False, ('>', 125.0)),
        ('RHOB', 'RHOB (g/cc)', '#D55E00', False, ('<', 2.0)),
        ('NPHI', 'NPHI (v/v)', '#009E73', False, ('>', 0.40)),
        ('RT', 'RT (ohm·m)', '#7828C8', True, ('>', 100.0))
    ]
    tracks = [t for t in candidate_tracks if t[0] in df.columns and df[t[0]].notna().any()]
    if not tracks:
        return None

    head_depth = float(df['DEPTH'].min())
    tail_depth = float(df['DEPTH'].max())

    fig, axes = plt.subplots(1, len(tracks), figsize=(4 * len(tracks), 9.5), sharey=True)
    if len(tracks) == 1:
        axes = [axes]
    fig.suptitle(f"{well_name} — Log Quality Control (Head, Tail, Pickups & Spikes)", fontsize=14, fontweight="bold", y=0.98)

    total_pickup_events = 0
    pickup_summary = {}

    for idx, (ax, (col, label, color, is_log, (op, thresh))) in enumerate(zip(axes, tracks)):
        vals = df[col].values
        depths = df['DEPTH'].values

        ax.plot(vals, depths, color=color, lw=1.4, zorder=2)
        ax.xaxis.set_ticks_position('top')
        ax.xaxis.set_label_position('top')
        ax.set_xlabel(label, color=color, fontweight='bold', fontsize=10, labelpad=6)
        ax.tick_params(axis='x', colors=color, top=True, labeltop=True, bottom=False, labelbottom=False)
        ax.grid(True, linestyle='--', alpha=0.6, color='#666666')

        if is_log:
            ax.set_xscale('log')
            ax.grid(True, which='minor', linestyle=':', alpha=0.4, color='#888888')

        # Threshold-based spike detection
        valid_mask = np.isfinite(vals)
        if valid_mask.any():
            clean_vals = np.where(valid_mask, vals, np.nanmedian(vals))
            search_sig = np.log10(np.clip(clean_vals, 1e-6, None)) if is_log else clean_vals
            prom = 1.5 * np.nanstd(search_sig)
            p_idx, _ = find_peaks(search_sig if op == '>' else -search_sig, prominence=prom)
            if op == '>':
                p_idx = [i for i in p_idx if vals[i] > thresh]
            else:
                p_idx = [i for i in p_idx if vals[i] < thresh]

            if len(p_idx) > 0:
                ax.scatter(
                    vals[p_idx], depths[p_idx], color='red', s=95, edgecolors='darkred',
                    lw=1.0, zorder=5, label='Major Spike Endpoint' if idx == 0 else None
                )

            # Tool Pickups / Flat Lines (diff == 0)
            is_flat = (pd.Series(vals).diff().abs() == 0).values & valid_mask
            pickup_count = int(is_flat.sum())
            pickup_summary[col] = pickup_count
            total_pickup_events += pickup_count
            if pickup_count > 0:
                ax.scatter(
                    vals[is_flat], depths[is_flat], color='gold', edgecolor='darkgoldenrod',
                    marker='s', s=35, zorder=4, label='Tool Pickup / Flat Line' if total_pickup_events == pickup_count else None
                )

        # Logging Head & Tail lines
        ax.axhline(y=head_depth, color='darkgreen', linestyle=':', lw=2.0, zorder=4,
                   label=f'Logging Head ({head_depth:.1f} m)' if idx == 0 else None)
        ax.axhline(y=tail_depth, color='darkorange', linestyle=':', lw=2.0, zorder=4,
                   label=f'Logging Tail ({tail_depth:.1f} m)' if idx == 0 else None)

    axes[0].set_ylabel('Depth (m)', fontweight='bold', fontsize=10)
    axes[0].invert_yaxis()

    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hi, li in zip(h, l):
            if li not in labels:
                handles.append(hi)
                labels.append(li)
    if handles:
        axes[0].legend(handles, labels, loc='lower left', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.5)

    breakdown = ', '.join([f'{k}: {v}' for k, v in pickup_summary.items()])
    fig.text(
        0.5, 0.925, f'Total Tool Pickups / Flat Samples Detected: {total_pickup_events} ({breakdown})',
        ha='center', va='center', fontsize=10, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#FFF8DC', edgecolor='goldenrod', lw=1.1)
    )
    plt.subplots_adjust(top=0.84, wspace=0.14)
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig


def plot_qc_histograms(df, present_logs):
    """Practical 2: Histograms & IQR Outlier Fence Bounds."""
    qc_cols = [c for c in ['GR', 'CALI', 'RHOB', 'NPHI', 'RT', 'DT'] if c in present_logs]
    if not qc_cols:
        return None

    fig, axes = plt.subplots(1, len(qc_cols), figsize=(3.2 * len(qc_cols), 3.8))
    if len(qc_cols) == 1:
        axes = [axes]
    fig.suptitle("Log Value Distributions & IQR Outlier Fence Bounds", fontsize=12, fontweight="bold")

    for ax, col in zip(axes, qc_cols):
        vals = df[col].dropna()
        if col == 'RT':
            vals = np.log10(vals[vals > 0])
            ax.set_xlabel("log10(RT)", fontweight="bold")
        else:
            ax.set_xlabel(col, fontweight="bold")
        ax.hist(vals, bins=30, color="#2b5c8f", edgecolor="white", alpha=0.85)
        q25, q75 = np.percentile(vals, [25, 75])
        iqr = q75 - q25
        ax.axvline(q25 - 1.5 * iqr, color="red", ls="--", lw=1.1, label="IQR Bounds")
        ax.axvline(q75 + 1.5 * iqr, color="red", ls="--", lw=1.1)
        ax.grid(True, ls=":", alpha=0.5)

    axes[0].set_ylabel("Frequency", fontweight="bold")
    plt.tight_layout()
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig