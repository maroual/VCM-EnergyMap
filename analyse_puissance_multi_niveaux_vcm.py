
# -*- coding: utf-8 -*-
"""
VCM-EnergyMap
Analyse multi-niveaux de la puissance CPU Package RAPL.

- Analyse séparée S2, S3, S4 et V5.
- Comparaison inter-séquences.
- Puissance par configuration, encodeur, décodeur, image et composant.
- Analyse GOP, résolution et checkpoint.
- Aucune modification des résultats sources.
- Sortie horodatée, sans écrasement.
"""

from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import re
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent

CAMPAIGNS = [
    ROOT / "results" / "VCM_EnergyMap" / "exp3_v52_8f_r8_base134",
    ROOT / "results" / "VCM_EnergyMap" / "exp3_visdrone_GLOBAL_36_r8",
    ROOT / "results" / "VCM_EnergyMap" / "exp3_visdrone_GOP2_4_8_512x288_r8",
]

INCOMPLETE_CONFIGS = {
    "S3_G02_768x432_base_4_gop2_768x432_base_4_VisDrone_S3_medium_n8_r8"
}

OUTPUT_ROOT = ROOT / "results" / "VCM_EnergyMap"

# ---------------------------------------------------------
# OUTILS
# ---------------------------------------------------------

def read_csv(path):
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return pd.DataFrame()


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def get_sequence(name):
    for seq in ["S2", "S3", "S4", "V5"]:
        if re.search(r"(?<![A-Za-z0-9])" + seq + r"(?![A-Za-z0-9])",
                     name, re.IGNORECASE):
            return seq

    if "videos_5" in name.lower():
        return "V5"

    return "UNKNOWN"


def get_metadata(folder):
    config = read_json(folder / "config_resolved.json")
    name = folder.name

    sequence = get_sequence(name)

    gop = config.get("gop", config.get("gop_size"))
    if gop is None:
        match = re.search(r"(?:gop|_G)(2|4|8)", name, re.I)
        gop = match.group(1) if match else "UNKNOWN"

    resolution = config.get("resolution")
    if isinstance(resolution, (list, tuple)):
        resolution = "x".join(map(str, resolution))

    if not resolution:
        match = re.search(r"(768x432|512x288|384x216)", name)
        resolution = match.group(1) if match else "UNKNOWN"

    checkpoint = config.get("checkpoint")
    if not checkpoint:
        match = re.search(r"base_[134]", name)
        checkpoint = match.group(0) if match else "UNKNOWN"

    return {
        "sequence": sequence,
        "gop": str(gop),
        "resolution": str(resolution),
        "checkpoint": str(checkpoint),
        "config_folder": name
    }


def valid_repetitions(folder):
    df = read_csv(folder / "repeat_summary.csv")

    if df.empty:
        return pd.DataFrame()

    if "valid" in df.columns:
        df = df[
            df["valid"].astype(str).str.lower().isin(
                ["true", "1", "1.0"]
            )
        ]

    if "repeat" in df.columns:
        df = df.drop_duplicates("repeat")

    if len(df) < 8:
        return pd.DataFrame()

    return df.head(8)


def safe_sum(df, column):
    if column not in df.columns:
        return np.nan

    return pd.to_numeric(
        df[column], errors="coerce"
    ).sum(min_count=1)


def safe_mean(df, column):
    if column not in df.columns:
        return np.nan

    return pd.to_numeric(
        df[column], errors="coerce"
    ).mean()


# ---------------------------------------------------------
# PUISSANCE PAR CONFIGURATION
# ---------------------------------------------------------

def calculate_configuration(folder):

    repetitions = valid_repetitions(folder)

    if repetitions.empty:
        return None

    meta = get_metadata(folder)

    result = meta.copy()
    result["n_repetitions"] = len(repetitions)

    for direction in ["enc", "dec"]:

        time_col = direction + "_time_sum_s"
        energy_col = (
            direction + "_energy_cpu_pkg_gross_sum_j"
        )

        total_time = safe_sum(repetitions, time_col)
        total_energy = safe_sum(repetitions, energy_col)

        result[direction + "_time_s"] = total_time
        result[direction + "_energy_j"] = total_energy

        if pd.notna(total_time) and total_time > 0:
            result[direction + "_power_w"] = (
                total_energy / total_time
            )
        else:
            result[direction + "_power_w"] = np.nan

    total_time = (
        result["enc_time_s"] + result["dec_time_s"]
    )

    total_energy = (
        result["enc_energy_j"] + result["dec_energy_j"]
    )

    result["codec_time_s"] = total_time
    result["codec_energy_j"] = total_energy

    result["codec_power_w"] = (
        total_energy / total_time
        if total_time > 0 else np.nan
    )

    # Nombre d'images réellement mesurées
    if "enc_n_frames" in repetitions:
        nframes = safe_sum(repetitions, "enc_n_frames")
    else:
        nframes = 8 * len(repetitions)

    result["n_frames_measured"] = nframes

    result["enc_energy_j_per_image"] = (
        result["enc_energy_j"] / nframes
        if nframes > 0 else np.nan
    )

    result["dec_energy_j_per_image"] = (
        result["dec_energy_j"] / nframes
        if nframes > 0 else np.nan
    )

    result["codec_energy_j_per_image"] = (
        total_energy / nframes
        if nframes > 0 else np.nan
    )

    result["bitrate_bps"] = safe_mean(
        repetitions, "seq_bitrate_file_bps"
    )

    result["psnr_db"] = safe_mean(
        repetitions, "psnr_dec_png8_db_mean"
    )

    result["energy_status"] = (
        ";".join(
            sorted(
                set(
                    repetitions.get(
                        "energy_resolution_statuses",
                        pd.Series(["unknown"])
                    ).dropna().astype(str)
                )
            )
        )
    )

    result["n_energy_reportable"] = safe_sum(
        repetitions, "n_energy_reportable"
    )

    return result


# ---------------------------------------------------------
# PUISSANCE PAR IMAGE
# ---------------------------------------------------------

def calculate_frame_power(folder):

    df = read_csv(folder / "frame_measurements.csv")

    if df.empty:
        return pd.DataFrame()

    meta = get_metadata(folder)

    for col in [
        "energy_cpu_pkg_gross_j",
        "time_task_s",
        "power_cpu_pkg_avg_w"
    ]:
        if col not in df.columns:
            df[col] = np.nan

        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    # Garder les lignes de mesure globales des images,
    # et éviter de compter simultanément les sous-composants.
    if "row_kind" in df.columns:
        kinds = df["row_kind"].fillna("").astype(str).str.lower()

        mask = kinds.str.contains(
            "frame_total|total_frame|frame-total",
            regex=True
        )

        if mask.any():
            df = df[mask].copy()

    if "direction" in df.columns:
        df = df[
            df["direction"].astype(str).str.lower().isin(
                ["enc", "dec", "encode", "decode",
                 "encoder", "decoder"]
            )
        ].copy()

    if df.empty:
        return df

    df["power_recalculated_w"] = (
        df["energy_cpu_pkg_gross_j"]
        / df["time_task_s"].where(df["time_task_s"] > 0)
    )

    # Comparer la puissance instrumentée et la puissance E/t.
    df["power_difference_w"] = (
        df["power_cpu_pkg_avg_w"]
        - df["power_recalculated_w"]
    )

    df["power_used_w"] = df["power_cpu_pkg_avg_w"].fillna(
        df["power_recalculated_w"]
    )

    for key, value in meta.items():
        df[key] = value

    return df


# ---------------------------------------------------------
# PUISSANCE PAR COMPOSANT
# ---------------------------------------------------------

def calculate_component_power(folder):

    df = read_csv(folder / "component_stats_by_type.csv")

    if df.empty:
        return pd.DataFrame()

    required = [
        "direction",
        "component",
        "n_frames",
        "time_profiler_s_mean",
        "energy_cpu_pkg_gross_j_mean"
    ]

    if not all(c in df.columns for c in required):
        return pd.DataFrame()

    for col in [
        "n_frames",
        "time_profiler_s_mean",
        "energy_cpu_pkg_gross_j_mean"
    ]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    # La puissance moyenne par composant est E/t.
    # On conserve aussi les valeurs pondérées par le nombre
    # de mesures pour les analyses agrégées.
    df["component_power_w"] = (
        df["energy_cpu_pkg_gross_j_mean"]
        / df["time_profiler_s_mean"].where(
            df["time_profiler_s_mean"] > 0
        )
    )

    df["weighted_time_s"] = (
        df["n_frames"] * df["time_profiler_s_mean"]
    )

    df["weighted_energy_j"] = (
        df["n_frames"] * df["energy_cpu_pkg_gross_j_mean"]
    )

    meta = get_metadata(folder)

    for key, value in meta.items():
        df[key] = value

    return df


# ---------------------------------------------------------
# GRAPHIQUES
# ---------------------------------------------------------

def save_bar(df, x, y, title, ylabel, path):

    if df.empty or y not in df.columns:
        return

    plt.figure(figsize=(12, 6))

    plt.bar(
        df[x].astype(str),
        df[y]
    )

    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_gop(df, sequence_folder, sequence):

    if df.empty:
        return

    # Comparaison des GOP à résolution et checkpoint identiques
    for resolution in df["resolution"].unique():

        sub = df[df["resolution"] == resolution]

        if sub.empty:
            continue

        grouped = sub.groupby(
            "gop", as_index=False
        )["codec_power_w"].mean()

        save_bar(
            grouped,
            "gop",
            "codec_power_w",
            f"{sequence} — Puissance selon GOP — {resolution}",
            "Puissance moyenne CPU Package (W)",
            sequence_folder / f"puissance_GOP_{resolution}.png"
        )


def plot_resolution(df, sequence_folder, sequence):

    if df.empty:
        return

    for gop in df["gop"].unique():

        sub = df[df["gop"] == gop]

        grouped = sub.groupby(
            "resolution", as_index=False
        )["codec_power_w"].mean()

        save_bar(
            grouped,
            "resolution",
            "codec_power_w",
            f"{sequence} — Puissance selon résolution — GOP {gop}",
            "Puissance moyenne CPU Package (W)",
            sequence_folder / f"puissance_resolution_GOP{gop}.png"
        )


def plot_representative_power(frame_df, sequence_folder, sequence):

    if frame_df.empty:
        return

    # Sélection d'une configuration représentative :
    # première configuration alphabétique disponible.
    config_name = sorted(
        frame_df["config_folder"].dropna().unique()
    )[0]

    df = frame_df[
        frame_df["config_folder"] == config_name
    ].copy()

    if df.empty:
        return

    df["time_task_s"] = pd.to_numeric(
        df["time_task_s"], errors="coerce"
    )

    df["elapsed_s"] = df["time_task_s"].fillna(0).cumsum()

    plt.figure(figsize=(12, 6))

    for direction, sub in df.groupby("direction"):

        sub = sub.sort_values(
            ["repeat", "frame"]
            if {"repeat", "frame"}.issubset(sub.columns)
            else ["elapsed_s"]
        )

        plt.plot(
            sub["elapsed_s"],
            sub["power_used_w"],
            marker=".",
            linewidth=1,
            label=str(direction)
        )

    plt.title(
        f"{sequence} — Puissance moyenne par image\n{config_name}"
    )
    plt.xlabel("Temps cumulé (s)")
    plt.ylabel("Puissance moyenne par image (W)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        sequence_folder / "puissance_execution_representative.png",
        dpi=180
    )

    plt.close()


def plot_components(component_df, folder, sequence):

    if component_df.empty:
        return

    for direction, sub in component_df.groupby("direction"):

        grouped = sub.groupby(
            "component", as_index=False
        ).agg(
            energy=("weighted_energy_j", "sum"),
            time=("weighted_time_s", "sum")
        )

        grouped["power_w"] = (
            grouped["energy"]
            / grouped["time"].where(grouped["time"] > 0)
        )

        grouped = grouped.sort_values(
            "power_w", ascending=False
        )

        save_bar(
            grouped,
            "component",
            "power_w",
            f"{sequence} — Puissance par composant — {direction}",
            "Puissance moyenne (W)",
            folder / f"puissance_composants_{direction}.png"
        )


# ---------------------------------------------------------
# COMPARAISON ENTRE SEQUENCES
# ---------------------------------------------------------

def inter_sequence_comparison(df, output):

    if df.empty:
        return

    df = df[
        df["sequence"].isin(["S2", "S3", "S4", "V5"])
    ].copy()

    df.to_csv(
        output / "comparaison_inter_sequences_complete.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Comparaison équitable : mêmes paramètres expérimentaux.
    shared = df.groupby(
        ["gop", "resolution", "checkpoint"]
    ).filter(
        lambda group: group["sequence"].nunique() >= 2
    )

    shared.to_csv(
        output / "comparaison_inter_sequences_parametres_communs.csv",
        index=False,
        encoding="utf-8-sig"
    )

    metrics = [
        ("codec_power_w", "Puissance codec (W)"),
        ("enc_power_w", "Puissance encodeur (W)"),
        ("dec_power_w", "Puissance décodeur (W)"),
        ("codec_energy_j_per_image", "Énergie par image (J/image)")
    ]

    for column, label in metrics:

        if shared.empty or column not in shared.columns:
            continue

        pivot = shared.pivot_table(
            index=["gop", "resolution", "checkpoint"],
            columns="sequence",
            values=column,
            aggfunc="mean"
        )

        if pivot.empty:
            continue

        ax = pivot.plot(
            kind="bar",
            figsize=(13, 6)
        )

        ax.set_title(
            "Comparaison des séquences — " + label
        )
        ax.set_ylabel(label)
        ax.set_xlabel("GOP / résolution / checkpoint")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        plt.savefig(
            output / f"comparaison_{column}.png",
            dpi=180
        )

        plt.close()


# ---------------------------------------------------------
# PROGRAMME PRINCIPAL
# ---------------------------------------------------------

def main():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output = OUTPUT_ROOT / f"PUISSANCE_MULTI_NIVEAUX_{timestamp}"

    output.mkdir(parents=True, exist_ok=False)

    all_configs = []
    all_frames = []
    all_components = []

    print("\n===== ANALYSE VCM-ENERGYMAP =====\n")

    for campaign in CAMPAIGNS:

        if not campaign.exists():
            print("[ABSENT]", campaign)
            continue

        print("[CAMPAGNE]", campaign.name)

        for repeat_file in campaign.rglob("repeat_summary.csv"):

            folder = repeat_file.parent

            if folder.name in INCOMPLETE_CONFIGS:
                print("[EXCLUE - INCOMPLETE]", folder.name)
                continue

            if not (folder / "config_resolved.json").exists():
                continue

            result = calculate_configuration(folder)

            if result is None:
                print("[EXCLUE - moins de 8 répétitions]", folder.name)
                continue

            all_configs.append(result)

            frame_data = calculate_frame_power(folder)

            if not frame_data.empty:
                all_frames.append(frame_data)

            component_data = calculate_component_power(folder)

            if not component_data.empty:
                all_components.append(component_data)

    if not all_configs:
        raise RuntimeError(
            "Aucune configuration complète avec 8 répétitions."
        )

    configs = pd.DataFrame(all_configs)

    frames = (
        pd.concat(all_frames, ignore_index=True)
        if all_frames else pd.DataFrame()
    )

    components = (
        pd.concat(all_components, ignore_index=True)
        if all_components else pd.DataFrame()
    )

    # Tableaux globaux
    configs.to_csv(
        output / "puissance_par_configuration.csv",
        index=False,
        encoding="utf-8-sig"
    )

    if not frames.empty:
        frames.to_csv(
            output / "puissance_par_image.csv",
            index=False,
            encoding="utf-8-sig"
        )

    if not components.empty:
        components.to_csv(
            output / "puissance_par_composant.csv",
            index=False,
            encoding="utf-8-sig"
        )

    # Analyses séparées par séquence
    for sequence in ["S2", "S3", "S4", "V5"]:

        subset = configs[
            configs["sequence"] == sequence
        ].copy()

        if subset.empty:
            print("[INFO] Pas de configuration pour", sequence)
            continue

        print(
            f"[SEQUENCE {sequence}] "
            f"{len(subset)} configurations complètes"
        )

        folder = output / sequence
        folder.mkdir(exist_ok=True)

        subset.to_csv(
            folder / f"{sequence}_tableau_puissance.csv",
            index=False,
            encoding="utf-8-sig"
        )

        save_bar(
            subset,
            "config_folder",
            "enc_power_w",
            f"{sequence} — Puissance encodeur",
            "W",
            folder / "01_puissance_encodeur.png"
        )

        save_bar(
            subset,
            "config_folder",
            "dec_power_w",
            f"{sequence} — Puissance décodeur",
            "W",
            folder / "02_puissance_decodeur.png"
        )

        save_bar(
            subset,
            "config_folder",
            "codec_power_w",
            f"{sequence} — Puissance totale codec",
            "W",
            folder / "03_puissance_codec.png"
        )

        save_bar(
            subset,
            "config_folder",
            "codec_energy_j_per_image",
            f"{sequence} — Énergie par image",
            "J/image",
            folder / "04_energie_par_image.png"
        )

        plot_gop(subset, folder, sequence)
        plot_resolution(subset, folder, sequence)

        if not frames.empty:

            sf = frames[
                frames["sequence"] == sequence
            ].copy()

            if not sf.empty:

                sf.to_csv(
                    folder / f"{sequence}_puissance_par_image.csv",
                    index=False,
                    encoding="utf-8-sig"
                )

                plot_representative_power(
                    sf, folder, sequence
                )

        if not components.empty:

            sc = components[
                components["sequence"] == sequence
            ].copy()

            if not sc.empty:

                sc.to_csv(
                    folder / f"{sequence}_decomposition_composants.csv",
                    index=False,
                    encoding="utf-8-sig"
                )

                plot_components(
                    sc, folder, sequence
                )

    # Comparaison entre les séquences
    inter_sequence_comparison(configs, output)

    # Rapport de qualité et limites
    report = {
        "date": timestamp,
        "nombre_configurations": len(configs),
        "configurations_par_sequence":
            configs["sequence"].value_counts().to_dict(),
        "definition_puissance":
            "Somme énergie CPU package gross / somme temps mesuré",
        "scope":
            "CPU Package RAPL uniquement; pas toute la machine",
        "metrologie":
            "Vérifier energy_resolution_status et energy_reportable. "
            "Les mesures pending_characterisation ne sont pas "
            "validées métrologiquement.",
        "puissance_temporelle":
            "Puissance moyenne par image en fonction du temps cumulé; "
            "ce n'est pas une mesure instantanée continue.",
        "composants":
            "Les puissances de composants sont calculées à partir "
            "des moyennes par composant. Vérifier la fiabilité "
            "des partitions et ne pas additionner les composants "
            "imbriqués comme s'ils étaient indépendants.",
        "precision_yolo":
            "Non calculée par ce script. Nécessite l'évaluateur YOLO "
            "avec les annotations."
    }

    with open(
        output / "RAPPORT_ANALYSE.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("\n==========================================")
    print("ANALYSE TERMINEE")
    print("==========================================")
    print("Configurations :", len(configs))
    print("Résultats :", output)
    print("\nSéquences :")
    print(configs["sequence"].value_counts())
    print("\nLa précision YOLO sera ajoutée par le script")
    print("d'évaluation de détection.")
    print("==========================================\n")


if __name__ == "__main__":
    main()
