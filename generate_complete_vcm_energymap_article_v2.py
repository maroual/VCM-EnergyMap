from pathlib import Path
from datetime import datetime
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import generate_complete_vcm_energymap_article_v2_base as base

RESULTS = base.RESULTS
CAMPAIGNS = base.CAMPAIGNS
TARGET_RATIO = 0.90
KEYS = ["sequence", "gop", "width", "height", "checkpoint"]
PREC = "precision_conf025_iou050"
FRAMES = pd.DataFrame()


FRAME_PRECISION = pd.DataFrame()
REPEATS = pd.DataFrame()


def attach_yolo(repeats, means, global_metrics):
    df = repeats.copy()
    gm = global_metrics.copy()

    # Normalisation des cles experimentales
    for c in ["gop", "width", "height", "repeat"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if c in gm.columns and c != "repeat":
            gm[c] = pd.to_numeric(gm[c], errors="coerce")

    for c in ["sequence", "checkpoint"]:
        df[c] = df[c].astype(str).str.strip()

    gm["sequence"] = gm["sequence"].astype(str).str.strip()

    # Le checkpoint est encode dans config_id YOLO
    gm["checkpoint"] = (
        gm["config_id"].astype(str)
        .str.extract(r"(base_\d+)", expand=False)
    )

    gm["variant"] = (
        gm["variant"].astype(str).str.lower().str.strip()
    )
    gm[PREC] = pd.to_numeric(gm[PREC], errors="coerce")

    # Precision originale : une valeur par configuration
    original = gm[gm["variant"] == "original"].copy()
    original_precision = (
        original.groupby(KEYS, dropna=False)[PREC]
        .mean()
        .reset_index()
        .rename(columns={PREC: "precision_original_repeat"})
    )

    # Precision reconstruite : une valeur par configuration et repetition
    reconstructed = gm[gm["variant"] == "reconstructed"].copy()
    reconstructed["repeat"] = pd.to_numeric(
        reconstructed["repeat"], errors="coerce"
    )
    reconstructed = reconstructed.dropna(subset=["repeat"])

    reconstructed_precision = (
        reconstructed.groupby(KEYS + ["repeat"], dropna=False)[PREC]
        .mean()
        .reset_index()
        .rename(columns={PREC: "precision_reconstructed_repeat"})
    )

    # Jointure : originale par configuration, reconstruite par repetition
    df = df.merge(
        original_precision,
        on=KEYS,
        how="left",
        validate="many_to_one"
    )
    df = df.merge(
        reconstructed_precision,
        on=KEYS + ["repeat"],
        how="left",
        validate="many_to_one"
    )

    # Energie et temps YOLO : conservation du traitement existant
    for mode in ["original", "reconstructed"]:
        df[f"yolo_{mode}_j_per_image"] = np.nan
        df[f"yolo_{mode}_time_s_per_image"] = np.nan

    cache = {}
    for idx, row in df.iterrows():
        folder = Path(str(row.get("source_folder", "")))
        path = folder / "metrics" / "yolo_energy_measurements.csv"
        key = str(path)

        if key not in cache:
            if path.exists():
                e = pd.read_csv(path)
                for c in ["repeat", "n_images",
                          "energy_cpu_pkg_gross_j", "duration_s"]:
                    if c in e.columns:
                        e[c] = pd.to_numeric(e[c], errors="coerce")
                if "valid" in e.columns:
                    e = e[e["valid"].astype(str).str.lower().isin(
                        ["true", "1"]
                    )]
                cache[key] = e
            else:
                cache[key] = pd.DataFrame()

        e = cache[key]
        if e.empty:
            continue

        rep = pd.to_numeric(
            pd.Series([row.get("repeat")]), errors="coerce"
        ).iloc[0]
        e = e[e["repeat"] == rep]

        for mode in ["original", "reconstructed"]:
            m = e[e["mode"].astype(str).str.lower().str.strip() == mode]
            if m.empty:
                continue
            r = m.iloc[0]
            n = r.get("n_images", np.nan)
            energy = r.get("energy_cpu_pkg_gross_j", np.nan)
            duration = r.get("duration_s", np.nan)

            if pd.notna(n) and n > 0:
                df.at[idx, f"yolo_{mode}_j_per_image"] = energy / n
                df.at[idx, f"yolo_{mode}_time_s_per_image"] = duration / n

    df["chain_energy_j_per_image"] = (
        df["energy_cpu_pkg_j_per_frame"] +
        df["yolo_reconstructed_j_per_image"]
    )

    # Alias de compatibilite
    df["map50_mean"] = df["precision_reconstructed_repeat"]
    df["map50_std"] = np.nan
    df["original_map50_mean"] = df["precision_original_repeat"]
    df["original_map50_std"] = np.nan

    return df
def aggregate_configs(df):
    d = df.copy()
    numeric_cols = [
        "seq_bitrate_payload_bps", "time_enc_dec_s",
        "energy_cpu_pkg_j_per_frame",
        "enc_time_sum_s", "dec_time_sum_s",
        "enc_energy_cpu_pkg_gross_sum_j",
        "dec_energy_cpu_pkg_gross_sum_j",
        "precision_reconstructed_repeat",
        "precision_original_repeat",
        "yolo_original_j_per_image",
        "yolo_reconstructed_j_per_image",
        "chain_energy_j_per_image",
        "yolo_original_time_s_per_image",
        "yolo_reconstructed_time_s_per_image",
        "n_energy_reportable", "n_frames_for_energy"
    ]
    for c in numeric_cols:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")

    keys = ["sequence", "gop", "width", "height", "checkpoint", "config_id", "campaign"]
    g = d.groupby(keys, dropna=False)

    out = g.agg(
        n_repeats=("repeat", "nunique"),
        bitrate_mean_bps=("seq_bitrate_payload_bps", "mean"),
        bitrate_std_bps=("seq_bitrate_payload_bps", "std"),
        time_mean_s=("time_enc_dec_s", "mean"),
        time_std_s=("time_enc_dec_s", "std"),
        codec_energy_j_per_image=("energy_cpu_pkg_j_per_frame", "mean"),
        codec_energy_std_j_per_image=("energy_cpu_pkg_j_per_frame", "std"),
        enc_time_mean_s=("enc_time_sum_s", "mean"),
        dec_time_mean_s=("dec_time_sum_s", "mean"),
        enc_energy_total_mean_j=("enc_energy_cpu_pkg_gross_sum_j", "mean"),
        dec_energy_total_mean_j=("dec_energy_cpu_pkg_gross_sum_j", "mean"),
        enc_n_frames_mean=("enc_n_frames", "mean"),
        dec_n_frames_mean=("dec_n_frames", "mean"),
        precision_mean=("precision_reconstructed_repeat", "mean"),
        precision_std=("precision_reconstructed_repeat", "std"),
        original_precision_mean=("precision_original_repeat", "mean"),
        original_precision_std=("precision_original_repeat", "std"),
        yolo_original_j_per_image=("yolo_original_j_per_image", "mean"),
        yolo_original_energy_std=("yolo_original_j_per_image", "std"),
        yolo_reconstructed_j_per_image=("yolo_reconstructed_j_per_image", "mean"),
        yolo_reconstructed_energy_std=("yolo_reconstructed_j_per_image", "std"),
        chain_energy_j_per_image=("chain_energy_j_per_image", "mean"),
        chain_energy_std_j_per_image=("chain_energy_j_per_image", "std"),
        yolo_original_time_s_per_image=("yolo_original_time_s_per_image", "mean"),
        yolo_reconstructed_time_s_per_image=("yolo_reconstructed_time_s_per_image", "mean"),
        n_energy_reportable=("n_energy_reportable", "sum"),
        n_frames_for_energy=("n_frames_for_energy", "mean")
    ).reset_index()

    out["target_precision"] = out["original_precision_mean"] * TARGET_RATIO
    out["meets_target"] = (
        out["precision_mean"].notna() &
        out["target_precision"].notna() &
        (out["precision_mean"] >= out["target_precision"])
    )

    # Compatibilite avec les anciens exports
    out["map50_mean"] = out["precision_mean"]
    out["map50_std"] = out["precision_std"]
    out["original_map50_mean"] = out["original_precision_mean"]
    out["original_map50_std"] = out["original_precision_std"]
    out["target_map50"] = out["target_precision"]
    return out



def plot_frame_precision_energy(data, folder, sequence, variable):
    """
    Energie par image = codec enc + codec dec + YOLO reconstruit/image.
    La contribution YOLO est une moyenne par image de chaque repetition.
    La precision est celle de chaque image reconstruite.
    """
    global FRAMES, FRAME_PRECISION, REPEATS

    if FRAME_PRECISION.empty or FRAMES.empty or REPEATS.empty:
        (folder / "02b_DONNEES_PAR_IMAGE_ABSENTES.txt").write_text(
            "Donnees par image indisponibles.", encoding="utf-8"
        )
        return

    keys = ["sequence", "gop", "resolution", "checkpoint", "repeat"]

    # Configurations autorisees dans le groupe courant
    selected = data[["sequence", "gop", "width", "height", "checkpoint"]].copy()
    selected["gop"] = pd.to_numeric(selected["gop"], errors="coerce")
    selected["resolution"] = (
        selected["width"].astype(str).str.replace(r"\.0$", "", regex=True)
        + "x" +
        selected["height"].astype(str).str.replace(r"\.0$", "", regex=True)
    )
    selected["checkpoint"] = selected["checkpoint"].astype(str).str.strip()
    selected = selected.drop_duplicates()

    selected_keys = set(
        selected[["sequence", "gop", "resolution", "checkpoint"]]
        .itertuples(index=False, name=None)
    )

    # A. Energie et temps codec : somme encodage + decodage par image
    p = FRAMES.copy()
    p["sequence"] = p["sequence"].astype(str).str.strip()
    p["gop"] = pd.to_numeric(p["gop"], errors="coerce")
    p["repeat"] = pd.to_numeric(p["repeat"], errors="coerce")
    p["frame"] = pd.to_numeric(p["frame"], errors="coerce")
    p["energy_cpu_pkg_gross_j"] = pd.to_numeric(
        p["energy_cpu_pkg_gross_j"], errors="coerce"
    )
    p["time_task_s"] = pd.to_numeric(p["time_task_s"], errors="coerce")
    p["resolution"] = p["resolution"].astype(str).str.strip()
    p["checkpoint"] = p["checkpoint"].astype(str).str.strip()

    p = p[
        (p["sequence"] == sequence)
        & (p["direction"].astype(str).str.lower().isin(["enc", "dec"]))
    ].copy()

    p = p[
        p.apply(
            lambda r: (
                r["sequence"], r["gop"], r["resolution"], r["checkpoint"]
            ) in selected_keys,
            axis=1
        )
    ].copy()

    power_keys = keys + ["frame"]
    codec = (
        p.groupby(power_keys, dropna=False)
        .agg(
            codec_energy_j=("energy_cpu_pkg_gross_j", "sum"),
            codec_time_s=("time_task_s", "sum"),
            frame_type=("type", "first"),
            n_directions=("direction", "nunique")
        )
        .reset_index()
    )

    # B. Precision YOLO reconstruite par image
    m = FRAME_PRECISION.copy()
    m = m[
        (m["sequence"].astype(str).str.strip() == sequence)
        & (m["variant"].astype(str).str.lower().str.strip() == "reconstructed")
    ].copy()

    m["sequence"] = m["sequence"].astype(str).str.strip()
    m["gop"] = pd.to_numeric(m["gop"], errors="coerce")
    m["width"] = pd.to_numeric(m["width"], errors="coerce")
    m["height"] = pd.to_numeric(m["height"], errors="coerce")
    m["repeat"] = pd.to_numeric(m["repeat"], errors="coerce")
    m["frame"] = pd.to_numeric(m["original_frame_index"], errors="coerce") - 1
    m["precision"] = pd.to_numeric(
        m["precision_conf025_iou050"], errors="coerce"
    )

    cp = m["checkpoint"].astype(str).str.strip()
    cp_num = pd.to_numeric(cp, errors="coerce")
    m["checkpoint"] = cp.where(
        cp.str.startswith("base_"),
        "base_" + cp_num.fillna(-1).astype(int).astype(str)
    )
    m["resolution"] = (
        m["width"].astype("Int64").astype(str)
        + "x" +
        m["height"].astype("Int64").astype(str)
    )

    m = m.dropna(subset=["gop", "repeat", "frame", "precision"])
    m = m[
        m.apply(
            lambda r: (
                r["sequence"], r["gop"], r["resolution"], r["checkpoint"]
            ) in selected_keys,
            axis=1
        )
    ].copy()

    # C. Energie YOLO reconstruit par image et par repetition
    r = REPEATS.copy()
    r["sequence"] = r["sequence"].astype(str).str.strip()
    r["gop"] = pd.to_numeric(r["gop"], errors="coerce")
    r["width"] = pd.to_numeric(r["width"], errors="coerce")
    r["height"] = pd.to_numeric(r["height"], errors="coerce")
    r["repeat"] = pd.to_numeric(r["repeat"], errors="coerce")
    r["resolution"] = (
        r["width"].astype("Int64").astype(str)
        + "x" +
        r["height"].astype("Int64").astype(str)
    )
    r["checkpoint"] = r["checkpoint"].astype(str).str.strip()
    r = r[
        [
            "sequence", "gop", "resolution", "checkpoint", "repeat",
            "yolo_reconstructed_j_per_image"
        ]
    ].drop_duplicates(subset=keys)

    # D. Jointure precision + energie codec + energie YOLO
    frame_data = m.merge(
        codec, on=power_keys, how="inner", validate="one_to_one"
    )
    frame_data = frame_data.merge(
        r, on=keys, how="left", validate="many_to_one"
    )

    frame_data["yolo_reconstructed_j_per_image"] = pd.to_numeric(
        frame_data["yolo_reconstructed_j_per_image"], errors="coerce"
    )
    frame_data["chain_energy_j_per_image"] = (
        frame_data["codec_energy_j"]
        + frame_data["yolo_reconstructed_j_per_image"]
    )

    frame_data = frame_data.dropna(
        subset=["chain_energy_j_per_image", "precision"]
    )

    if frame_data.empty:
        (folder / "02b_DONNEES_PAR_IMAGE_ABSENTES.txt").write_text(
            "Aucune jointure valide entre precision et energie par image.",
            encoding="utf-8"
        )
        return

    # Moyenne des repetitions pour chaque image et configuration
    frame_data["frame_type"] = (
        frame_data["frame_type"].astype(str).str.upper()
    )
    summary = (
        frame_data.groupby(
            ["gop", "resolution", "checkpoint", "frame", "frame_type"],
            dropna=False
        )
        .agg(
            energy_mean=("chain_energy_j_per_image", "mean"),
            precision_mean=("precision", "mean"),
            n_repeats=("repeat", "nunique")
        )
        .reset_index()
    )

    # E. Couleur = valeur du parametre compare
    if variable == "resolution":
        summary["variant"] = summary["resolution"]
    elif variable == "checkpoint":
        summary["variant"] = summary["checkpoint"]
    else:
        summary["variant"] = "GOP" + summary["gop"].astype(int).astype(str)

    fig, ax = plt.subplots(figsize=(9, 6))
    marker_labels_done = set()

    for variant, part in summary.groupby("variant", sort=True):
        part = part.sort_values("frame")
        parameter_palettes = {
            "resolution": {
                "768x432": "#2878B5",
                "512x288": "#E69F00",
                "384x216": "#26966F",
            },
            "checkpoint": {
                "base_1": "#2878B5",
                "base_3": "#E69F00",
                "base_4": "#26966F",
            },
            "gop": {
                "GOP2": "#2878B5",
                "GOP4": "#E69F00",
                "GOP8": "#26966F",
            },
        }
        color = parameter_palettes.get(variable, {}).get(
            str(variant), "#777777"
        )

        ax.plot(
            part["energy_mean"],
            part["precision_mean"],
            linewidth=1.3,
            alpha=0.75,
            color=color,
            label=str(variant)
        )

        for frame_type, marker in [("I", "o"), ("P", "s")]:
            points = part[part["frame_type"] == frame_type]
            if points.empty:
                continue

            marker_label = (
                f"Image {frame_type}" if frame_type not in marker_labels_done
                else "_nolegend_"
            )
            ax.scatter(
                points["energy_mean"],
                points["precision_mean"],
                color=color,
                marker=marker,
                s=58,
                edgecolors="black",
                linewidths=0.45,
                label=marker_label,
                zorder=3
            )
            marker_labels_done.add(frame_type)

    ax.set_xlabel(
        "Energie CPU Package totale par image (J) : "
        "codec enc + codec dec + YOLO reconstruit"
    )
    ax.set_ylabel("Precision YOLO par image")
    ax.set_title(
        f"{sequence} - {variable} : precision vs energie par image"
    )
    ax.grid(alpha=0.25)
    ax.legend(title="Parametre / type d'image", fontsize=8)
    ax.text(
        0.01, 0.01,
        "Chaque point = moyenne des repetitions pour une image. "
        "YOLO = energie moyenne par image de la repetition.",
        transform=ax.transAxes,
        fontsize=7,
        va="bottom"
    )
    fig.tight_layout()
    fig.savefig(folder / "02b_precision_vs_energie_par_image.png", dpi=180)
    plt.close(fig)

    frame_data.to_csv(
        folder / "02b_donnees_precision_energie_par_image.csv",
        index=False,
        encoding="utf-8-sig"
    )



def plot_group(data, folder, sequence, group_name, variable):
    d = data.copy()
    d = d.dropna(subset=["precision_mean"])
    if d.empty:
        (folder / "DONNEES_PRECISION_MANQUANTES.txt").write_text(
            "Aucune precision disponible pour ce groupe.", encoding="utf-8")
        return

    labels = []
    for _, r in d.iterrows():
        if variable == "resolution":
            labels.append(f'{int(r.width)}x{int(r.height)}')
        elif variable == "checkpoint":
            labels.append(str(r.checkpoint))
        else:
            labels.append(f'GOP{int(r.gop)}')

    # Palette constante pour identifier le parametre compare.
    parameter_palettes = {
        "resolution": {
            "768x432": "#2878B5",
            "512x288": "#E69F00",
            "384x216": "#26966F",
        },
        "checkpoint": {
            "base_1": "#2878B5",
            "base_3": "#E69F00",
            "base_4": "#26966F",
        },
        "gop": {
            "GOP2": "#2878B5",
            "GOP4": "#E69F00",
            "GOP8": "#26966F",
        },
    }
    palette = parameter_palettes.get(variable, {})
    color_for_label = lambda label: palette.get(label, "#777777")

    # 01 - Precision vs debit : couleur = parametre compare
    fig, ax = plt.subplots(figsize=(8, 5))

    for i, (_, row) in enumerate(d.iterrows()):
        label = labels[i]
        std = row["precision_std"]
        yerr = None if pd.isna(std) else std

        ax.errorbar(
            row["bitrate_mean_bps"] / 1000,
            row["precision_mean"],
            yerr=yerr,
            fmt="o",
            capsize=3,
            color=color_for_label(label),
            label=label
        )

    ax.set_xlabel("Debit (kbit/s)")
    ax.set_ylabel("Precision YOLO")
    ax.set_title(
        f"{sequence} - {group_name}: precision vs debit "
        f"({variable})"
    )
    ax.grid(alpha=.25)
    ax.legend(title="Parametre compare")
    fig.tight_layout()
    fig.savefig(folder / "01_precision_vs_debit.png", dpi=180)
    plt.close(fig)

    # 02 - Precision vs energie : couleur = parametre compare
    fig, ax = plt.subplots(figsize=(8, 5))

    for i, (_, row) in enumerate(d.iterrows()):
        label = labels[i]
        std = row["precision_std"]
        yerr = None if pd.isna(std) else std

        ax.errorbar(
            row["chain_energy_j_per_image"],
            row["precision_mean"],
            yerr=yerr,
            fmt="o",
            capsize=3,
            color=color_for_label(label),
            label=label
        )

    # YOLO original : reference neutre, distincte des configurations VCM.
    if d["yolo_original_j_per_image"].notna().any():
        ax.scatter(
            d["yolo_original_j_per_image"],
            d["original_precision_mean"],
            color="#444444",
            marker="D",
            label="YOLO original",
            zorder=4
        )

    ax.set_xlabel("Energie CPU Package par image (J)")
    ax.set_ylabel("Precision YOLO")
    ax.set_title(
        f"{sequence} - {group_name}: precision vs energie/image "
        f"({variable})"
    )
    ax.grid(alpha=.25)
    ax.legend(title="Parametre / reference")
    fig.tight_layout()
    fig.savefig(folder / "02_precision_vs_energie_chaine.png", dpi=180)
    plt.close(fig)

    # 02b - Precision et energie pour chaque image
    plot_frame_precision_energy(d, folder, sequence, variable)

    # 03 - Decomposition du temps et de l'energie encodeur / decodeur
    x = np.arange(len(d))
    enc_n = d["enc_n_frames_mean"].replace(0, np.nan)
    dec_n = d["dec_n_frames_mean"].replace(0, np.nan)

    # Les temps et energies codec sont des totaux par repetition :
    # division par le nombre d'images pour obtenir des valeurs par image.
    enc_time = d["enc_time_mean_s"] / enc_n
    dec_time = d["dec_time_mean_s"] / dec_n
    yolo_time = d["yolo_reconstructed_time_s_per_image"]

    enc_energy = d["enc_energy_total_mean_j"] / enc_n
    dec_energy = d["dec_energy_total_mean_j"] / dec_n
    yolo_energy = d["yolo_reconstructed_j_per_image"]

    enc_time = enc_time.fillna(0)
    dec_time = dec_time.fillna(0)
    yolo_time = yolo_time.fillna(0)
    enc_energy = enc_energy.fillna(0)
    dec_energy = dec_energy.fillna(0)
    yolo_energy = yolo_energy.fillna(0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(x, enc_time, label="Encodage", color="tab:blue")
    axes[0].bar(x, dec_time, bottom=enc_time,
                label="Decodage", color="tab:orange")
    axes[0].bar(x, yolo_time, bottom=enc_time + dec_time,
                label="YOLO reconstruit", color="tab:green")
    axes[0].set_ylabel("Temps moyen (s/image)")
    axes[0].set_xlabel(f"Parametre compare : {variable}")
    axes[0].set_title("Decomposition du temps par image")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].legend()

    axes[1].bar(x, enc_energy, label="Encodage", color="tab:blue")
    axes[1].bar(x, dec_energy, bottom=enc_energy,
                label="Decodage", color="tab:orange")
    axes[1].bar(x, yolo_energy, bottom=enc_energy + dec_energy,
                label="YOLO reconstruit", color="tab:green")
    axes[1].set_ylabel("Energie CPU Package gross (J/image)")
    axes[1].set_xlabel(f"Parametre compare : {variable}")
    axes[1].set_title("Decomposition de l'energie par image")
    axes[1].set_xticks(x, labels, rotation=20)
    axes[1].legend()
    fig.suptitle(f"{sequence} - {group_name}: temps et energie")
    fig.tight_layout()
    fig.savefig(folder / "03_decomposition_temps_energie.png", dpi=180)
    plt.close(fig)

    # 04 - Puissance moyenne par image : toutes les configurations
    # Couleur = parametre ; trait = direction ; marqueur = type d'image.
    global FRAMES

    power_file = folder / "04_puissance_comparaison_parametres.png"
    plotted = False
    fig, ax = plt.subplots(figsize=(10, 6))

    if (
        not FRAMES.empty
        and "power_cpu_pkg_avg_w" in FRAMES.columns
        and "config_id_detected" in FRAMES.columns
    ):
        for i, (_, row) in enumerate(d.iterrows()):
            config_id = str(row["config_id"])
            label = labels[i]
            color = color_for_label(label)

            f = FRAMES[
                (FRAMES["sequence_detected"].astype(str) == str(sequence))
                & (
                    FRAMES["config_id_detected"].astype(str)
                    == config_id
                )
            ].copy()

            if f.empty:
                continue

            f["power_cpu_pkg_avg_w"] = pd.to_numeric(
                f["power_cpu_pkg_avg_w"], errors="coerce"
            )
            f["frame"] = pd.to_numeric(f["frame"], errors="coerce")
            f["repeat"] = pd.to_numeric(f["repeat"], errors="coerce")

            f = f.dropna(
                subset=["frame", "repeat", "power_cpu_pkg_avg_w"]
            )

            # Une mediane par image et direction, sur les repetitions.
            summary_power = (
                f.groupby(
                    ["direction", "frame"],
                    dropna=False
                )
                .agg(
                    power_median=("power_cpu_pkg_avg_w", "median"),
                    frame_type=("type", "first"),
                    n_repeats=("repeat", "nunique")
                )
                .reset_index()
            )

            for direction, part in summary_power.groupby("direction"):
                part = part.sort_values("frame")
                direction_text = str(direction).lower()

                if direction_text == "enc":
                    linestyle = "-"
                    direction_label = "Encodage"
                elif direction_text == "dec":
                    linestyle = "--"
                    direction_label = "Decodage"
                else:
                    linestyle = ":"
                    direction_label = str(direction)

                ax.plot(
                    part["frame"],
                    part["power_median"],
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.6,
                    label=f"{label} - {direction_label}"
                )

                # Cercles = I-frames ; carres = P-frames.
                for frame_type, marker in [("I", "o"), ("P", "s")]:
                    points = part[
                        part["frame_type"].astype(str).str.upper()
                        == frame_type
                    ]
                    if not points.empty:
                        ax.scatter(
                            points["frame"],
                            points["power_median"],
                            color=color,
                            marker=marker,
                            s=48,
                            edgecolors="black",
                            linewidths=0.35,
                            zorder=3
                        )

                plotted = True

    if plotted:
        ax.set_xlabel("Indice de l'image")
        ax.set_ylabel(
            "Puissance moyenne CPU Package par intervalle d'image (W)"
        )
        ax.set_title(
            f"{sequence} - puissance par image : {group_name}"
        )
        ax.grid(alpha=.25)
        ax.legend(title="Parametre - direction", fontsize=8)
        ax.text(
            0.01, 0.01,
            "Mediane des repetitions ; cercles = I-frames ; "
            "carres = P-frames ; trait continu = encodage ; "
            "pointille = decodage.",
            transform=ax.transAxes,
            fontsize=7,
            va="bottom"
        )
        fig.tight_layout()
        fig.savefig(power_file, dpi=180)
        plt.close(fig)
    else:
        plt.close(fig)
        (folder / "04_PUISSANCE_NON_DISPONIBLE.txt").write_text(
            "Mesures de puissance par image absentes pour ce groupe.",
            encoding="utf-8"
        )

    # 05 - Tableau de precision cible
    table = d.copy()
    table["configuration"] = labels
    table["precision_cible_90pct"] = table["target_precision"]
    table["cible_atteinte"] = table["meets_target"]
    keep = [
        "configuration", "n_repeats", "precision_mean", "precision_std",
        "original_precision_mean", "original_precision_std",
        "precision_cible_90pct", "bitrate_mean_bps",
        "codec_energy_j_per_image", "yolo_reconstructed_j_per_image",
        "chain_energy_j_per_image", "meets_target", "n_energy_reportable"
    ]
    table[[c for c in keep if c in table.columns]].to_csv(
        folder / "05_tableau_precision_cible.csv",
        index=False, encoding="utf-8-sig"
    )


def build_groups(configs, outdir):
    report = []
    for sequence in ["S2", "S3", "S4", "V5"]:
        video = configs[configs["sequence"] == sequence].copy()
        definitions = [
            ("A_resolution_GOP4_base1", "resolution",
             video[(video["gop"] == 4) & (video["checkpoint"] == "base_1")],
             ["768x432", "512x288", "384x216"]),
            ("B_checkpoint_GOP4_768x432", "checkpoint",
             video[(video["gop"] == 4) & (video["width"] == 768) & (video["height"] == 432)],
             ["base_1", "base_3", "base_4"]),
            ("C_GOP_base1_768x432", "gop",
             video[(video["checkpoint"] == "base_1") & (video["width"] == 768) & (video["height"] == 432)],
             [2, 4, 8])
        ]

        for name, variable, subset, expected in definitions:
            group_dir = outdir / sequence / name
            group_dir.mkdir(parents=True, exist_ok=True)

            if variable == "resolution":
                present = {
                    f"{int(r.width)}x{int(r.height)}"
                    for r in subset.itertuples()
                    if pd.notna(r.width) and pd.notna(r.height)
                }
            elif variable == "checkpoint":
                present = set(subset["checkpoint"].dropna().astype(str))
            else:
                present = set(pd.to_numeric(subset["gop"], errors="coerce").dropna().astype(int))

            missing = [v for v in expected if v not in present]
            subset.to_csv(
                group_dir / "tableau_configurations.csv",
                index=False, encoding="utf-8-sig"
            )
            plot_group(subset, group_dir, sequence, name, variable)

            report.append({
                "video": sequence,
                "groupe": name,
                "variable": variable,
                "n_configurations": len(subset),
                "variantes_attendues": ";".join(map(str, expected)),
                "variantes_disponibles": ";".join(map(str, sorted(present, key=str))),
                "variantes_manquantes": ";".join(map(str, missing)),
                "statut": "COMPLET" if not missing else "A_COMPLETER"
            })

    result = pd.DataFrame(report)
    result.to_csv(
        outdir / "bilan_12_groupes_et_experiences_manquantes.csv",
        index=False, encoding="utf-8-sig"
    )
    return result


def main():
    global FRAMES, FRAME_PRECISION, REPEATS
    if not RESULTS.exists():
        raise SystemExit(f"Resultats introuvables : {RESULTS}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = RESULTS / f"ARTICLE_ANALYSE_{stamp}"
    outdir.mkdir(parents=True, exist_ok=False)

    print("\n===== VCM-ENERGYMAP ANALYSE ARTICLE V2 =====")
    print("Sortie :", outdir)

    repeats, FRAMES, components = base.collect_campaigns()

    # Chargement des mesures reelles de puissance CPU Package par image.
    power_source = (
        RESULTS
        / "PUISSANCE_MULTI_NIVEAUX_20261206_212600"
        / "puissance_par_image.csv"
    )
    if not power_source.exists():
        raise FileNotFoundError(
            f"Fichier de puissance introuvable : {power_source}"
        )

    power_frames = pd.read_csv(power_source)
    required_power_columns = {
        "sequence", "config_id", "repeat", "frame",
        "direction", "power_cpu_pkg_avg_w", "energy_reportable"
    }
    missing_power_columns = required_power_columns - set(power_frames.columns)
    if missing_power_columns:
        raise ValueError(
            f"Colonnes manquantes dans le fichier de puissance : "
            f"{sorted(missing_power_columns)}"
        )

    power_frames["sequence_detected"] = power_frames["sequence"].astype(str)
    power_frames["config_id_detected"] = power_frames["config_id"].astype(str)
    FRAMES = power_frames

    # Precisons YOLO originales et reconstruites pour chaque image
    frame_precision_source = (
        RESULTS
        / "YOLO_MAP_PRECISION_20261207_003103"
        / "metrics_par_image.csv"
    )
    if not frame_precision_source.exists():
        raise FileNotFoundError(
            f"Fichier YOLO par image introuvable : {frame_precision_source}"
        )
    FRAME_PRECISION = pd.read_csv(frame_precision_source)


    print("Mesures de puissance chargees :", len(FRAMES))
    print("Configurations de puissance :", FRAMES["config_id_detected"].nunique())
    print(
        "Mesures avec energie reportable :",
        int(FRAMES["energy_reportable"].fillna(False).astype(bool).sum())
    )
    print("Repetitions collectees :", len(repeats))
    print("Mesures par image :", len(FRAMES))
    print("Mesures composants :", len(components))

    repeats = base.remove_duplicate_campaigns(repeats)
    repeats = base.derive_metrics(repeats)
    means, global_metrics = base.load_yolo()
    repeats = attach_yolo(repeats, means, global_metrics)
    REPEATS = repeats.copy()
    configs = aggregate_configs(repeats)

    repeats.to_csv(outdir / "repetitions_mesures_et_yolo.csv",
                   index=False, encoding="utf-8-sig")
    configs.to_csv(outdir / "synthese_configurations.csv",
                   index=False, encoding="utf-8-sig")

    configs[configs["meets_target"] == True].to_csv(
        outdir / "configurations_atteignant_cible_precision.csv",
        index=False, encoding="utf-8-sig"
    )

    group_report = build_groups(configs, outdir)

    if not components.empty:
        base.export_components(components, outdir)
    if not FRAMES.empty:
        base.export_frame_analyses(FRAMES, outdir)

    audit = {
        "date_generation": stamp,
        "nombre_repetitions": int(len(repeats)),
        "nombre_configurations": int(len(configs)),
        "nombre_configurations_avec_precision": int(configs["precision_mean"].notna().sum()),
        "nombre_configurations_avec_reference_originale": int(configs["original_precision_mean"].notna().sum()),
        "nombre_groupes": int(len(group_report)),
        "groupes_complets": int((group_report["statut"] == "COMPLET").sum()),
        "groupes_a_completer": int((group_report["statut"] == "A_COMPLETER").sum()),
        "metrique_detection": "precision_conf025_iou050",
        "seuil_precision": "90% de la precision YOLO originale de la meme configuration",
        "energie_chaine_par_image": "energie codec encodeur + decodeur par image + energie YOLO reconstruit par image",
        "energie_yolo": "fichiers yolo_energy_measurements.csv, appariement par repeat",
        "perimetre_energie": "CPU Package uniquement, pas energie totale de la machine",
        "energie_composants": "ne pas presenter comme validee si n_energy_reportable vaut zero",
        "puissance": "mesure moyenne par image issue de power_cpu_pkg_avg_w, pas signal continu P(t)",
        "precision_energie_par_image": "precision individuelle par image; energie codec enc+dec par image + energie YOLO reconstruite moyenne par image de la repetition",
        "lecture_seule": True
    }
    (outdir / "audit_execution.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    readme = """VCM-ENERGYMAP - ANALYSE ARTICLE V2

Les resultats sources ne sont pas modifies.
Aucune nouvelle experience n'est lancee.

Les 12 groupes couvrent S2, S3, S4 et V5 :
- A_resolution_GOP4_base1
- B_checkpoint_GOP4_768x432
- C_GOP_base1_768x432

Chaque groupe contient :
01_precision_vs_debit.png
02_precision_vs_energie_chaine.png
02b_precision_vs_energie_par_image.png
03_decomposition_temps_energie.png
04_puissance_execution_representative.png (si mesures disponibles)
05_tableau_precision_cible.csv

La precision utilise precision_conf025_iou050.
La cible vaut 90% de la precision YOLO originale de la meme configuration.

L'energie de la chaine par image additionne :
energie encodeur/image + energie decodeur/image + energie YOLO reconstruit/image.
L'energie YOLO est divisee par n_images une seule fois.
L'energie codec issue de repeat_summary est divisee par le nombre d'images une seule fois.

Les mesures CPU Package ne representent pas l'energie totale de la machine.
Verifier les statuts de reportabilite avant toute conclusion metrologique.
La puissance par image n'est pas une mesure continue P(t).
Le graphique 02b presente la precision de chaque image reconstruite.
L'energie YOLO ajoutee a chaque image est la moyenne par image de sa repetition,
et non une mesure YOLO individuelle propre a cette image.
"""
    (outdir / "LISEZ_MOI.txt").write_text(readme, encoding="utf-8")

    print("\n===== ANALYSE TERMINEE =====")
    print("Configurations :", len(configs))
    print("Repetitions :", len(repeats))
    print("Groupes complets :", int((group_report["statut"] == "COMPLET").sum()))
    print("Groupes a completer :", int((group_report["statut"] == "A_COMPLETER").sum()))
    print("Dossier :", outdir)


if __name__ == "__main__":
    main()
