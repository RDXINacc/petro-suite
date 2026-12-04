# PETRO-SUITE // Subsurface Well Log Evaluation Engine

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LAS Version](https://img.shields.io/badge/CWLS_LAS-1.2_%2F_2.0-0EA5E9)](#)
[![Author](https://img.shields.io/badge/Author-Rajdeep_Das-38BDF8)](https://github.com/RDXINacc)

**PETRO-SUITE** is a modular, interactive web application built with Streamlit for automated petrophysical well log evaluation, quality control, rock-physics cross-plotting, and synthetic seismic modeling. Designed to generalize across CWLS `.las` datasets, the engine ingests single or multiple logging runs, resolves vendor-specific curve mnemonics, validates core log completeness, and executes end-to-end formation evaluation over user-defined depth intervals.

---

## Key Capabilities

* **Multi-LAS Ingestion & Outer Depth Merging:** Uploads one or more `.las` files (e.g., separate Triple Combo and Sonic/Spectral GR runs), normalizes file-specific `NULL` sentinels (such as `-999.25`), and performs an outer depth merge with automatic fallback patching across overlapping runs.
* **Automated Vendor Mnemonic Standardization:** Maps proprietary service-company mnemonics (Schlumberger, Halliburton, Baker Hughes, Weatherford) into canonical petrophysical curves (`DEPTH`, `GR`, `CALI`, `BS`, `RHOB`, `NPHI`, `RT`, `RESM`, `RESS`, `DT`, `DTS`, `PEF`) while preventing duplicate column collisions.
* **Automated Missing-Curve Audit & Graceful Degradation:** Scans the selected depth window for core curves (`GR`, `CALI`, `RHOB`, `NPHI`, `RT`, `DT`), flags missing or all-null channels with structured warnings, and dynamically derives missing parameters (such as computing compressional velocity $V_p$ from sonic slowness $\Delta t$ when `VP` is absent).
* **Direction-Agnostic Depth Filtering:** Handles both incremental (top-down) and decremental (bottom-up) logging runs and depth inputs safely using `min()` and `max()` boundary normalization.
* **Batched Parameter Execution:** Isolates depth bounds, matrix/fluid constants, Archie parameters, mud properties, and Net Pay cutoffs inside a sidebar form (`st.form`) so calculations and plots update only when **▶ Run Petrophysical Analysis** is triggered.
* **Publication-Grade Exports:** Provides one-click 200-DPI PNG downloads for every composite log and cross-plot, alongside full CSV export of the computed petrophysical dataset.

---

## Repository Architecture

The codebase is decoupled into six focused modules for maintainability and isolated debugging:

```text
petrophysical-well-log-app/
├── app.py                  # Main Streamlit UI, custom CSS/typography, sidebar form, tabs & exports
├── data_loader.py          # Multi-LAS parser, mnemonic alias mapper, depth slicer & curve audit
├── petrophysics.py         # Core petrophysical & rock-physics computation engine
├── plots_qc_combo.py       # Triple Combo log, 4-track Log QC (pickups/spikes), & IQR histograms
├── plots_petro.py          # Vsh models, 3-porosity suite, N–D crossover, Pickett/Rwa, Sw/Sxo & lithology
├── plots_advanced.py       # Porosity–Vp cross-plots, N–D cross-plot & synthetic seismogram
└── requirements.txt        # Python package dependencies
```

---

## Petrophysical & Geophysical Workflow

### 1. Triple Combo & Log Quality Control (`plots_qc_combo.py`)
* **Triple Combo Display:** Standard 3-track composite featuring Gamma Ray (`GR`) + Caliper (`CALI`) vs. Bit Size (`BS`), logarithmic Deep/Medium Resistivity (`RT`, `RESM`), and compatible-scale Bulk Density (`RHOB`) + reversed Neutron Porosity (`NPHI`).
* **Automated Log QC:** Scans `GR`, `RHOB`, `NPHI`, and `RT` for stationary tool pickups / flat-line intervals ($\lvert\Delta x\rvert = 0$), threshold-based noise spikes via prominence peak detection, logging head/tail depths, and interquartile range (IQR) outlier fences.

### 2. Shale Volume ($V_{sh}$) Multi-Model Evaluation (`petrophysics.py`, `plots_petro.py`)
Computes Gamma Ray Index ($I_{GR}$) using 5th and 95th percentile sand/shale baselines and evaluates five empirical models simultaneously:
* **Linear $I_{GR}$**
* **Larionov (Tertiary / Unconsolidated Rocks)**
* **Larionov (Older / Consolidated Rocks — primary default)**
* **Clavier**
* **Steiber**

### 3. Porosity & Hydrocarbon Crossover (`petrophysics.py`, `plots_petro.py`)
* **Individual Porosities:** Density porosity ($\phi_D$), unit-normalized Neutron porosity ($\phi_N$), and Wyllie time-average Sonic porosity ($\phi_S$).
* **Total & Effective Porosity:** Root-mean-square Neutron–Density total porosity ($\phi_T$) and clay-corrected effective porosity ($\phi_e$), separating clay-bound pore space from effective movable pore volume.
* **Hydrocarbon Identification:** Side-by-side comparison of raw and shale-corrected $\phi_D$–$\phi_N$ overlays highlighting gas crossover ($\phi_D > \phi_N$).

### 4. Formation Water Resistivity ($R_w$) & Saturation (`petrophysics.py`, `plots_petro.py`)
* **$R_w$ Estimation:** Classical log-log Pickett Plot ($\log_{10} R_t$ vs. $\log_{10} \phi_e$) with clean water-zone filtering ($\lvert \phi_N - \phi_D \rvert \le 0.02$, $V_{sh} \le V_{sh,\text{cutoff}}$), continuous apparent water resistivity ($R_{wa}$), and flushed-zone Ratio Method ($R_{mf} \cdot R_t / R_{xo}$).
* **Environmental & Invasion Correction:** Caliper-based borehole washout adjustment and step-profile resistivity invasion correction ($R_{t,\text{corr}}$) when medium/shallow curves are present.
* **Archie Fluid Saturations:** Evaluates virgin-zone water saturation ($S_w$), flushed-zone saturation ($S_{xo}$), and movable hydrocarbon index ($S_{xo} - S_w$).

### 5. Lithology, Rock Physics & Synthetic Seismogram (`plots_petro.py`, `plots_advanced.py`)
* **Lithology & Net Pay Flagging:** Ternary matrix classification (Sandstone, Carbonate/Limestone, Shale via `PEF`, `RHOB`–`NPHI`, and $V_{sh}$) paired with cutoff-based Litho-Fluid flagging (Shale, Brine Sand, Hydrocarbon Pay Sand) and deterministic Net-to-Gross (NTG) metrics.
* **Rock-Physics Cross-Plots:** Effective porosity ($\phi_e$) vs. compressional velocity ($V_p$) color-coded by $V_{sh}$ and $S_w$, plus inverted-axis Neutron–Density cross-plots.
* **Synthetic Seismogram:** Computes compressional velocity $V_p$ (with automatic fallback $V_p = 304.8 / \Delta t\text{ km/s}$ when `VP` is absent), Acoustic Impedance ($Z = V_p \cdot \rho_b$), interface Reflection Coefficients ($R_c$), and source-wavelet convolved synthetic seismic traces.

---

## Local Installation & Execution

### 1. Clone the Repository
```bash
git clone [https://github.com/RDXINacc/petrophysical-well-log-app.git](https://github.com/RDXINacc/petrophysical-well-log-app.git)
cd petrophysical-well-log-app
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(On Windows systems where `python` is not mapped in PATH, use `py -m pip install -r requirements.txt`.)*

### 3. Launch the Streamlit Application
```bash
streamlit run app.py
```
*(Or on Windows via the Python launcher: `py -m streamlit run app.py`.)*

---

## Usage Guide

1. **Upload LAS File(s):** Open the left sidebar and upload one or multiple `.las` files under **1. Multi-LAS Ingestion**.
2. **Set Depth Window & Constants:** Enter your **Top Depth** and **Bottom Depth** (in meters), adjust matrix density ($\rho_{ma}$), fluid density ($\rho_{fl}$), matrix/fluid transit times ($\Delta t_{ma}, \Delta t_{fl}$), Archie parameters ($a, m, n, R_w, R_{mf}, R_m$), and Net Pay cutoffs ($V_{sh}$, $\phi_e$, $S_w$).
3. **Run Evaluation:** Click **▶ Run Petrophysical Analysis** at the bottom of the sidebar.
4. **Inspect & Export:** Navigate across the 6 analytical tabs to inspect curve diagnostics, download high-resolution PNG figures, or export the computed log table as a `.csv` file.

---
## Live Web Application

Try **PETRO-SUITE** live in your browser (no local setup required):

* **Live App URL:** [https://petro-suite-rdx.streamlit.app/](https://petro-suite-rdx.streamlit.app/)
* **Quick Share (LinkedIn / WhatsApp):** Upload one or more `.las` files, set your top/bottom depths and petrophysical constants in the sidebar, click **Run Petrophysical Analysis**, and export high-DPI charts or processed CSV tables directly from the browser.
---

## Author

* **Name:** Rajdeep Das
* **GitHub:** [https://github.com/RDXINacc](https://github.com/RDXINacc)
