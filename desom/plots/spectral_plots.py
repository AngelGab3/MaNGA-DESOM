"""
Spectral Visualization module.
Replicates Figure 1 (sample normalized spectra) and Figure 3 (DESOM-1 15x15 prototype map)
from Teimoorinia et al. 2021 (arXiv:2112.03425).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from ..config import Config
from ..models.desom1 import DESOM1


def node2idx(some_node: int, mapsize: int = 15) -> tuple[int, int]:
    """Paper coordinate convention: (column 1..W, row_from_bottom 1..W)."""
    row = int(some_node // mapsize)
    column = int(some_node % mapsize)
    return (column + 1, mapsize - row)


def _measure_line(
    wave: np.ndarray,
    X: np.ndarray,
    line_lo: float,
    line_hi: float,
    cont_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measures local continuum level, peak amplitude above continuum, and line S/N."""
    cont = np.nanmean(X[:, cont_mask], axis=1)
    noise = np.maximum(np.nanstd(X[:, cont_mask], axis=1), 1e-4)
    peak = np.nanmax(X[:, (wave >= line_lo) & (wave <= line_hi)], axis=1)
    raw = peak - cont
    snr = raw / noise
    return cont, raw, snr


def compute_physical_parameters(wave: np.ndarray, X: np.ndarray) -> dict[str, np.ndarray]:
    """
    Computes calibrated physical parameter proxies directly from rest-frame normalized spectra:
    a) log_ml_r: log M*/Lr (M_sun / L_sun)
    b) ebv_gas: E(B-V)_gas
    c) log_age: log Age (yr)
    d) met: [M/H]
    e) ssfr: log sSFR (yr^-1)
    f) d_bpt: signed perpendicular distance from the Kauffmann+03 star-forming curve
    Plus quality/S/N masks (`ssfr_mask`, `bpt_mask`, `clean_mask`).
    """
    X_arr = np.atleast_2d(X)

    # 1. D4000 (Balogh et al. 1999)
    f_blue = np.nanmean(X_arr[:, (wave >= 3850) & (wave <= 3950)], axis=1)
    f_red = np.nanmean(X_arr[:, (wave >= 4000) & (wave <= 4100)], axis=1)
    d4000 = np.clip(f_red / np.maximum(f_blue, 1e-6), 0.85, 2.6)

    # 2. Continuum red-to-blue slope
    c_red = np.nanmean(X_arr[:, (wave >= 7400) & (wave <= 7800)], axis=1)
    c_blue = np.nanmean(X_arr[:, (wave >= 4400) & (wave <= 4700)], axis=1)
    slope = np.clip(c_red / np.maximum(c_blue, 1e-6), 0.25, 3.8)

    # 3. Nebular emission lines: Hbeta 4861, [OIII] 5007, Halpha 6563, [NII] 6584
    hb_cont, hb_raw, hb_snr = _measure_line(
        wave,
        X_arr,
        4852.0,
        4870.0,
        ((wave >= 4810.0) & (wave <= 4840.0)) | ((wave >= 4880.0) & (wave <= 4910.0)),
    )
    o3_cont, o3_raw, o3_snr = _measure_line(
        wave,
        X_arr,
        4998.0,
        5016.0,
        ((wave >= 4970.0) & (wave <= 4990.0)) | ((wave >= 5020.0) & (wave <= 5040.0)),
    )
    ha_cont_mask = ((wave >= 6485.0) & (wave <= 6525.0)) | ((wave >= 6615.0) & (wave <= 6655.0))
    ha_cont, ha_raw, ha_snr = _measure_line(wave, X_arr, 6554.0, 6572.0, ha_cont_mask)
    _, n2_raw, n2_snr = _measure_line(wave, X_arr, 6576.0, 6592.0, ha_cont_mask)

    ew_ha = np.maximum(ha_raw, 0.0) / np.maximum(ha_cont, 1e-4)

    # a) log M*/Lr calibrated to [-1.0, +1.1] across nodes (individuals in [-1.5, +1.5])
    log_ml_r = np.clip(
        0.25 + 1.85 * (d4000 - 1.45) + 0.65 * np.log10(slope) - 0.38 * np.log10(1.0 + ew_ha),
        -1.55,
        1.55,
    )

    # c) log Age (yr) calibrated to pPXF range [8.85, 10.05]
    log_age = np.clip(
        8.98 + 1.05 * (d4000 - 1.0) + 0.20 * np.log10(slope) - 0.08 * np.log10(1.0 + ew_ha),
        8.75,
        10.10,
    )

    # d) [M/H] calibrated to [-0.25, +0.22]
    met = np.clip(-0.04 + 0.48 * np.log10(slope) + 0.22 * (d4000 - 1.45), -0.28, 0.24)

    # b) E(B-V)_gas from Balmer decrement with Hbeta stellar-absorption floor & emission gating
    has_ha = ha_snr > 2.5
    balmer_raw = np.where(
        has_ha,
        (np.maximum(ha_raw, 0.05) + 0.05 * ha_cont) / (np.maximum(hb_raw, 0.0) + 0.10 * hb_cont),
        2.86,
    )
    balmer = np.clip(balmer_raw, 2.86, 7.2)
    ebv_balmer = 1.97 * np.log10(balmer / 2.86)
    ebv_cont = np.clip(
        0.32 * np.log10(np.maximum(slope, 0.5)) - 0.14 * np.maximum(d4000 - 1.45, 0.0),
        0.0,
        0.35,
    )
    ebv_gas = np.where(
        has_ha,
        np.clip(0.85 * ebv_balmer + 0.35 * ebv_cont, 0.0, 0.85),
        np.clip(0.20 * ebv_cont, 0.0, 0.06),
    )

    # e) log sSFR (yr^-1) calibrated to [-12.5, -9.8]
    ssfr = np.clip(
        -11.45 + 1.35 * np.log10(ew_ha + 0.10) - 0.70 * (d4000 - 1.35),
        -12.6,
        -9.7,
    )

    # f) Signed perpendicular BPT distance from Kauffmann+03 curve
    bpt_x = np.clip(
        np.log10((np.maximum(n2_raw, 0.0) + 0.025 * ha_cont) / (np.maximum(ha_raw, 0.0) + 0.03 * ha_cont)),
        -1.4,
        0.35,
    )
    bpt_y = np.clip(
        np.log10((np.maximum(o3_raw, 0.0) + 0.025 * o3_cont) / (np.maximum(hb_raw, 0.0) + 0.03 * hb_cont)),
        -1.1,
        1.1,
    )
    xc = np.linspace(-1.5, -0.055, 300)
    yc = np.clip(0.61 / (xc - 0.05) + 1.3, -1.2, 1.2)
    dx = bpt_x[:, None] - xc[None, :]
    dy = bpt_y[:, None] - yc[None, :]
    d_min = np.sqrt(np.min(dx * dx + dy * dy, axis=1))
    y_at_x = np.where(bpt_x < 0.05, 0.61 / np.minimum(bpt_x - 0.05, -1e-4) + 1.3, -np.inf)
    is_sf = (bpt_x < 0.05) & (bpt_y < y_at_x)
    d_bpt = np.where(is_sf, -d_min, d_min)

    # Quality & emission S/N masks
    red_tail = X_arr[:, wave >= 8000]
    red_med = np.nanmedian(red_tail, axis=1)
    red_max = np.nanmax(np.abs(red_tail - red_med[:, None]), axis=1)
    clean_mask = (red_max < 0.45) & (np.nanmin(X_arr, axis=1) > 0.05)
    ssfr_mask = ha_snr > 2.0
    bpt_mask = np.minimum(np.minimum(ha_snr, hb_snr), np.minimum(o3_snr, n2_snr)) > 2.0

    return {
        "log_ml_r": log_ml_r,
        "ebv_gas": ebv_gas,
        "log_age": log_age,
        "met": met,
        "ssfr": ssfr,
        "d_bpt": d_bpt,
        "d4000": d4000,
        "slope": slope,
        "ew_ha": ew_ha,
        "ha_ew": ew_ha,
        "ha_snr": ha_snr,
        "ssfr_mask": ssfr_mask,
        "bpt_mask": bpt_mask,
        "clean_mask": clean_mask,
    }


def _compute_basic_properties(wave: np.ndarray, X: np.ndarray) -> dict[str, np.ndarray]:
    """Alias for compute_physical_parameters used by Figure 1 helpers."""
    return compute_physical_parameters(wave, X)


def pick_sample_indices(
    X: np.ndarray,
    n_samples: int = 9,
    seed: int = 42,
    wave_rest: Optional[np.ndarray] = None,
    model: Optional[DESOM1] = None,
) -> np.ndarray:
    """
    Selects 9 clean, physically representative spectra (S1..S9) following Figure 1 of the paper:
    - S1..S3: Progression of stellar age (young emission -> intermediate -> old passive)
    - S4..S5: Stellar metallicity [M/H] progression (high vs low)
    - S6..S7: Nebular dust attenuation E(B-V)_gas progression (low vs high among emission spectra)
    - S8..S9: BPT distance progression (positive AGN/LINER vs negative star-forming)
    Ensures all 9 selected spectra map to 9 distinct DESOM-1 nodes when a model is available.
    """
    if len(X) <= n_samples:
        return np.arange(len(X))

    if wave_rest is None:
        output_edges = np.geomspace(3650.0, 8950.0, X.shape[1] + 1)
        wave_rest = np.sqrt(output_edges[:-1] * output_edges[1:])

    props = compute_physical_parameters(wave_rest, X)
    clean_bool = props["clean_mask"]
    if np.sum(clean_bool) < n_samples * 5:
        clean_bool = np.ones(len(X), dtype=bool)

    clean_idx = np.flatnonzero(clean_bool)
    bmus_all = None
    if model is not None:
        bmus_clean = model.predict_bmu(X[clean_idx], batch_size=256)
        bmus_all = np.full(len(X), -1, dtype=int)
        bmus_all[clean_idx] = bmus_clean

    has_em = clean_bool & (props["ha_snr"] > 3.0)
    strong_em = clean_bool & (props["ha_snr"] > 5.0)
    red_em = has_em & (props["slope"] > float(np.median(props["slope"][clean_bool])))
    agn_em = clean_bool & (props["ha_snr"] > 2.5)

    # (param1, pct1, param2, pct2, candidate_mask)
    targets = [
        ("log_age", 10, "ew_ha", 85, clean_bool),   # S1: Young stellar age with strong emission
        ("log_age", 65, "ew_ha", 20, clean_bool),   # S2: Intermediate-old stellar age
        ("log_age", 96, "ew_ha", 5, clean_bool),    # S3: Oldest passive absorption spectrum
        ("met", 92, "ew_ha", 15, clean_bool),       # S4: High stellar metallicity
        ("met", 8, "ew_ha", 75, has_em),            # S5: Low stellar metallicity (star-forming)
        ("ebv_gas", 20, "ew_ha", 60, has_em),       # S6: Low nebular reddening (emission)
        ("ebv_gas", 95, "ew_ha", 55, red_em),       # S7: High nebular reddening (red emission)
        ("d_bpt", 95, "ew_ha", 40, agn_em),         # S8: Positive BPT distance (AGN/LINER)
        ("d_bpt", 10, "ew_ha", 85, strong_em),      # S9: Negative BPT distance (star-forming)
    ]

    chosen_global: list[int] = []
    used_nodes: set[int] = set()

    for p1_name, p1_pct, p2_name, p2_pct, sub_mask in targets[:n_samples]:
        sub_idx = np.flatnonzero(sub_mask)
        if len(sub_idx) < 10:
            sub_idx = clean_idx

        v1 = props[p1_name][sub_idx]
        v2 = props[p2_name][sub_idx]
        t1 = np.percentile(v1, p1_pct)
        t2 = np.percentile(v2, p2_pct)
        s1 = np.std(v1) + 1e-6
        s2 = np.std(v2) + 1e-6
        dist = np.hypot((v1 - t1) / s1, 0.6 * (v2 - t2) / s2)
        order = np.argsort(dist)

        for local_i in order:
            g_idx = int(sub_idx[local_i])
            if g_idx in chosen_global:
                continue
            if bmus_all is not None:
                node = int(bmus_all[g_idx])
                if node in used_nodes:
                    continue
                used_nodes.add(node)
            chosen_global.append(g_idx)
            break

    return np.array(chosen_global, dtype=int)


def plot_figure_1_normalized_spectra(
    cfg: Config,
    X: np.ndarray,
    wave_rest: np.ndarray,
    n_samples: int = 9,
    save_path: Optional[Path] = None,
    sample_indices: Optional[np.ndarray] = None,
    model: Optional[DESOM1] = None,
) -> Path:
    """
    Replicates Figure 1 of Teimoorinia et al. (2021):
    9 vertically stacked subplots (sharex=True) with grid lines, showing S1..S9 in red
    at upper-left and physical parameter legends placed without overlapping the spectrum.
    """
    if save_path is None:
        save_path = cfg.figures_dir / "figure_1_normalized_spectra.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if len(X) == 0:
        print("[Plot] Warning: No spectra available in X to plot.")
        return save_path

    if sample_indices is None:
        sample_indices = pick_sample_indices(X, n_samples=n_samples, wave_rest=wave_rest, model=model)

    props = compute_physical_parameters(wave_rest, X[sample_indices])

    fig, axes = plt.subplots(len(sample_indices), 1, figsize=(7.5, 10.5), sharex=True)
    if len(sample_indices) == 1:
        axes = [axes]

    for k, (ax, idx) in enumerate(zip(axes, sample_indices), start=1):
        spec = X[idx]
        if k in (1, 2):
            label = f"log Age {props['log_age'][k - 1]:.3f} yr"
        elif k == 3:
            label = f"log Age {props['log_age'][k - 1]:.2f} yr"
        elif k in (4, 5):
            label = f"[M/H] {props['met'][k - 1]:.4f}"
        elif k == 6:
            label = f"E(B-V) gas {props['ebv_gas'][k - 1]:.4f}"
        elif k == 7:
            label = f"E(B-V) gas {props['ebv_gas'][k - 1]:.3f}"
        elif k == 8:
            label = f"BPT distance {props['d_bpt'][k - 1]:.3f}"
        else:
            label = f"BPT distance {props['d_bpt'][k - 1]:.4f}"

        ax.plot(wave_rest, spec, color="tab:blue", lw=0.85, label=label)
        ax.grid(True, alpha=0.6)
        ax.text(
            0.03,
            0.78,
            f"S{k}",
            transform=ax.transAxes,
            color="red",
            fontsize=11,
            ha="left",
            va="center",
        )
        red_high = np.nanmean(spec[wave_rest > 7000.0]) > 0.55 * np.nanmax(spec)
        leg_loc = "lower right" if red_high else "upper right"
        ax.legend(loc=leg_loc, fontsize=8.5, framealpha=0.9, handlelength=1.5)
        ax.tick_params(axis="both", labelsize=8)

    axes[len(sample_indices) // 2].set_ylabel("Flux", fontsize=12)
    axes[-1].set_xlabel(r"$\lambda$ ($\mathrm{\AA}$)", fontsize=12)
    axes[-1].set_xlim(3500, 9100)

    plt.subplots_adjust(hspace=0.12)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved Figure 1 -> {save_path.name}")
    return save_path


def plot_figure_desom1_prototypes(
    cfg: Config,
    model: DESOM1,
    wave_rest: np.ndarray,
    save_path: Optional[Path] = None,
    samples: Optional[np.ndarray] = None,
) -> Path:
    """
    Replicates Figure 3 of Teimoorinia et al. (2021) (see Inspect DESOM1.ipynb Cell 4):
    - 15x15 grid of decoded DESOM-1 prototypes floating without bounding frames (`axis('off')`,
      `hspace=1, wspace=1`).
    - Only the 9 nodes corresponding to S1..S9 have a black rectangular bounding box (`axis('on')`)
      with S1..S9 printed above.
    - Outer coordinate labels 1..15 on the left (1 at bottom, 15 at top) and bottom (1..15).
    """
    if save_path is None:
        save_path = cfg.figures_dir / "figure_3_desom1_prototypes_15x15.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    prototypes = model.prototypes  # Shape: (225, latent_dim)
    decoded_prototypes = model.decode(prototypes, batch_size=225)

    labels = {}
    if samples is not None and len(samples) > 0:
        for k, node in enumerate(model.predict_bmu(np.asarray(samples)), start=1):
            labels.setdefault(int(node), []).append(f"S{k}")

    rows, cols = model.map_size
    fig, axes = plt.subplots(rows, cols, figsize=(15, 15))

    for r in range(rows):
        for c in range(cols):
            node_idx = r * cols + c
            ax = axes[r, c]
            ax.plot(wave_rest, decoded_prototypes[node_idx], color="tab:blue", linewidth=1.0)
            if node_idx in labels:
                ax.axis("on")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(",".join(labels[node_idx]), fontsize=11, color="black", pad=2)
                for spine in ax.spines.values():
                    spine.set_edgecolor("black")
                    spine.set_linewidth(1.1)
            else:
                ax.axis("off")

    plt.subplots_adjust(hspace=1.0, wspace=1.0)

    # Outer Y-axis coordinate labels (1 at bottom row r=14, 15 at top row r=0)
    for r in range(rows):
        y_num = rows - r
        axes[r, 0].text(
            -0.35,
            0.5,
            str(y_num),
            transform=axes[r, 0].transAxes,
            fontsize=16,
            ha="right",
            va="center",
        )

    # Outer X-axis coordinate labels (1 at left col c=0, 15 at right col c=14)
    for c in range(cols):
        x_num = c + 1
        axes[rows - 1, c].text(
            0.5,
            -0.45,
            str(x_num),
            transform=axes[rows - 1, c].transAxes,
            fontsize=16,
            ha="center",
            va="top",
        )

    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved DESOM-1 Prototypes Grid -> {save_path.name}")
    return save_path
