import numpy as np
import matplotlib.pyplot as plt


def plot_crossplots(df, well_name):
    """Practicals 10 & 11 (Case Study Part v): Porosity vs Vp (colored by Vsh & Sw) + N-D Cross-Plot."""
    has_vp = 'PHIE' in df.columns and 'VP' in df.columns and df['VP'].notna().any()
    has_nd = 'RHOB' in df.columns and 'NPHI' in df.columns and df['RHOB'].notna().any()

    if not has_vp and not has_nd:
        return None

    ncols = 3 if (has_vp and has_nd) else (2 if has_vp else 1)
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 5))
    if ncols == 1:
        axes = [axes]
    fig.suptitle(f"{well_name} — Petrophysical & Rock Physics Cross-Plots", fontsize=13, fontweight="bold")

    idx = 0
    if has_vp:
        # Plot 1: Porosity vs Vp colored by Vsh
        sc1 = axes[idx].scatter(df['PHIE'], df['VP'], c=df['VSH'], cmap='viridis_r', alpha=0.75, edgecolors='k', lw=0.25)
        plt.colorbar(sc1, ax=axes[idx], label="Shale Volume Vsh (v/v)")
        axes[idx].set_xlabel("Effective Porosity PHIE (v/v)", fontweight="bold")
        axes[idx].set_ylabel("Compressional Velocity Vp (m/s)", fontweight="bold")
        axes[idx].set_title("Porosity vs. Vp (by Vsh)", fontweight="bold")
        axes[idx].grid(True, ls=":", alpha=0.6)
        idx += 1

        # Plot 2: Porosity vs Vp colored by Water Saturation Sw
        if 'SW' in df.columns:
            sc2 = axes[idx].scatter(df['PHIE'], df['VP'], c=df['SW'], cmap='coolwarm_r', alpha=0.75, edgecolors='k', lw=0.25)
            plt.colorbar(sc2, ax=axes[idx], label="Water Saturation Sw (v/v)")
            axes[idx].set_xlabel("Effective Porosity PHIE (v/v)", fontweight="bold")
            axes[idx].set_ylabel("Compressional Velocity Vp (m/s)", fontweight="bold")
            axes[idx].set_title("Porosity vs. Vp (by Sw)", fontweight="bold")
            axes[idx].grid(True, ls=":", alpha=0.6)
            idx += 1

    if has_nd:
        c_vals = df['GR'] if 'GR' in df.columns else 'royalblue'
        sc3 = axes[idx].scatter(df['NPHI'], df['RHOB'], c=c_vals, cmap='plasma', alpha=0.75, edgecolors='k', lw=0.25)
        if 'GR' in df.columns:
            plt.colorbar(sc3, ax=axes[idx], label="Gamma Ray (GAPI)")
        axes[idx].set_ylim(2.95, 1.90)
        axes[idx].set_xlim(-0.05, 0.50)
        axes[idx].set_xlabel("Neutron Porosity NPHI (v/v)", fontweight="bold")
        axes[idx].set_ylabel("Bulk Density RHOB (g/cc)", fontweight="bold")
        axes[idx].set_title("Neutron–Density Cross-Plot", fontweight="bold")
        axes[idx].grid(True, ls=":", alpha=0.6)

    plt.tight_layout()
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig


def plot_synthetic_seismogram(df, well_name):
    """Practical 12: Acoustic Impedance, Reflection Coefficient & Synthetic Seismogram."""
    if not {'VP', 'AI', 'RC', 'SYNTHETIC'}.issubset(df.columns):
        return None

    fig, ax = plt.subplots(1, 5, figsize=(15, 9), sharey=True)
    fig.suptitle(f"{well_name} — Acoustic Impedance, Reflection Coefficient & Synthetic Seismogram", fontsize=13, fontweight="bold", y=0.97)

    for a in ax:
        a.set_ylim(df['DEPTH'].max(), df['DEPTH'].min())
        a.grid(True, ls=":", alpha=0.6)
        a.xaxis.set_ticks_position("top")
        a.xaxis.set_label_position("top")

    ax[0].plot(df['RHOB'], df['DEPTH'], color="firebrick", lw=1.0)
    ax[0].set_xlabel("Density RHOB (g/cc)", color="firebrick", fontweight="bold")
    ax[0].set_ylabel("Depth (m)", fontweight="bold")

    ax[1].plot(df['VP'], df['DEPTH'], color="navy", lw=1.0)
    ax[1].set_xlabel("Velocity Vp (m/s)", color="navy", fontweight="bold")

    ax[2].plot(df['AI'] / 1e6, df['DEPTH'], color="purple", lw=1.1)
    ax[2].set_xlabel("Acoustic Imp Z (10⁶ kg/m²s)", color="purple", fontweight="bold")

    ax[3].plot(df['RC'], df['DEPTH'], color="black", lw=0.9)
    ax[3].axvline(0, color="gray", lw=0.7)
    ax[3].set_xlabel("Reflection Coeff (Rc)", fontweight="bold")

    # Wiggle trace with positive peak shading
    syn = df['SYNTHETIC'].values
    d = df['DEPTH'].values
    ax[4].plot(syn, d, color="black", lw=1.0)
    ax[4].fill_betweenx(d, 0, syn, where=(syn > 0), color="black", alpha=0.75)
    ax[4].axvline(0, color="gray", lw=0.7)
    ax[4].set_xlabel("Synthetic Trace", fontweight="bold")

    plt.subplots_adjust(top=0.87, wspace=0.15)
    fig.text(0.99, 0.01, "Rajdeep Das • github.com/RDXINacc", ha="right", va="bottom", fontsize=8, color="gray", style="italic")
    return fig