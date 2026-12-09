
# -*- coding: utf-8 -*-
"""
VCM-EnergyMap - Analyse automatique pour l'article
-------------------------------------------------
- Lecture seule des campagnes expérimentales.
- Aucune expérience lancée.
- Aucun fichier source modifié.
- Création d'un nouveau dossier ARTICLE_ANALYSE_<date>.
- Analyse des 12 groupes : 4 vidéos x 3 comparaisons.

Dépendances :
    pip install pandas numpy matplotlib

Exécution :
    python generate_complete_vcm_energymap_article.py
"""

from pathlib import Path
from datetime import datetime
import re
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "VCM_EnergyMap"

CAMPAIGNS = [
    RESULTS / "exp3_v52_8f_r8_base134",
    RESULTS / "exp3_visdrone_GLOBAL_36_r8",
    RESULTS / "exp3_visdrone_GOP2_4_8_512x288_r8",
]

YOLO_DIR = RESULTS / "YOLO_MAP_PRECISION_20261207_003103"
YOLO_MEAN = YOLO_DIR / "metrics_moyenne_ecart_type_8_repetitions.csv"
YOLO_GLOBAL = YOLO_DIR / "metrics_global_par_repeat.csv"

TARGET_RATIO = 0.90

# ---------------------------------------------------------
# OUTILS
# ---------------------------------------------------------

def read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as exc:
        print(f"[AVERTISSEMENT] Impossible de lire {path}: {exc}")
        return pd.DataFrame()


def detect_sequence(text):
    s = str(text).lower()

    if "s2" in s or "s2_low" in s:
        return "S2"
    if "s3" in s or "s3_medium" in s:
        return "S3"
    if "s4" in s or "s4_high" in s:
        return "S4"
    if "v5" in s or "videos_5" in s:
        return "V5"

    return None


def detect_checkpoint(text):
    match = re.search(r"base[_-]?([134])", str(text).lower())

    if match:
        return "base_" + match.group(1)

    return None


def detect_resolution(text):
    match = re.search(
        r"(768|512|384)\s*[xX_]\s*(432|288|216)",
        str(text)
    )

    if match:
        return int(match.group(1)), int(match.group(2))

    return np.nan, np.nan


def detect_gop(text):
    match = re.search(r"gop[_-]?([248])", str(text).lower())

    if match:
        return int(match.group(1))

    return np.nan


def numeric(df, columns):
    for col in columns:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ---------------------------------------------------------
# 1. COLLECTE DES RESULTATS
# ---------------------------------------------------------

def collect_campaigns():

    all_repeats = []
    frame_files = []
    component_files = []

    for campaign in CAMPAIGNS:

        if not campaign.exists():
            print("[ABSENT]", campaign)
            continue

        print("\nLecture :", campaign.name)

        for summary_path in campaign.rglob("repeat_summary.csv"):

            folder = summary_path.parent
            summary = read_csv(summary_path)

            if summary.empty:
                continue

            frame_path = folder / "frame_measurements.csv"
            comp_path = folder / "component_stats_by_frame.csv"

            frames = read_csv(frame_path) if frame_path.exists() else pd.DataFrame()
            components = read_csv(comp_path) if comp_path.exists() else pd.DataFrame()

            # Métadonnées disponibles dans les mesures par image
            first = frames.iloc[0] if not frames.empty else pd.Series(dtype=object)

            config_id = str(first.get("config_id", folder.name))

            sequence = detect_sequence(
                str(folder) + " " + config_id + " " + str(first.get("seq", ""))
            )

            gop = first.get("gop", np.nan)
            if pd.isna(gop):
                gop = detect_gop(str(folder) + " " + config_id)

            checkpoint = detect_checkpoint(
                str(first.get("checkpoint", "")) + " " + str(folder)
            )

            width, height = detect_resolution(
                str(first.get("resolution", "")) + " " + config_id + " " + str(folder)
            )

            # Si la résolution est disponible dans les colonnes séparées
            if pd.isna(width):
                width = first.get("width", np.nan)
            if pd.isna(height):
                height = first.get("height", np.nan)

            data = summary.copy()

            data["sequence"] = sequence
            data["config_id"] = config_id
            data["gop"] = pd.to_numeric(gop, errors="coerce")
            data["checkpoint"] = checkpoint
            data["width"] = pd.to_numeric(width, errors="coerce")
            data["height"] = pd.to_numeric(height, errors="coerce")
            data["campaign"] = campaign.name
            data["source_folder"] = str(folder)

            if not frames.empty and "frame" in frames.columns:
                data["n_frames_observed"] = frames["frame"].nunique()
            else:
                data["n_frames_observed"] = np.nan

            all_repeats.append(data)

            if not frames.empty:
                frames = frames.copy()
                frames["sequence_detected"] = sequence
                frames["config_id_detected"] = config_id
                frames["campaign"] = campaign.name
                frame_files.append(frames)

            if not components.empty:
                components = components.copy()
                components["sequence_detected"] = sequence
                components["config_id_detected"] = config_id
                components["campaign"] = campaign.name
                component_files.append(components)

    if not all_repeats:
        raise RuntimeError(
            "Aucun repeat_summary.csv trouvé dans les campagnes."
        )

    repeats = pd.concat(all_repeats, ignore_index=True, sort=False)

    frames = (
        pd.concat(frame_files, ignore_index=True, sort=False)
        if frame_files else pd.DataFrame()
    )

    components = (
        pd.concat(component_files, ignore_index=True, sort=False)
        if component_files else pd.DataFrame()
    )

    return repeats, frames, components


# ---------------------------------------------------------
# 2. EVITER LES DOUBLONS ENTRE CAMPAGNES
# ---------------------------------------------------------

def remove_duplicate_campaigns(df):

    priority = {
        "exp3_visdrone_GOP2_4_8_512x288_r8": 3,
        "exp3_visdrone_GLOBAL_36_r8": 2,
        "exp3_v52_8f_r8_base134": 1,
    }

    df = df.copy()
    df["_priority"] = df["campaign"].map(priority).fillna(0)

    keys = [
        "sequence", "gop", "width", "height", "checkpoint"
    ]

    # Choisir la campagne prioritaire pour chaque configuration
    valid = df.dropna(subset=keys)

    selected = (
        valid.sort_values("_priority", ascending=False)
        .drop_duplicates(keys)[keys + ["campaign"]]
        .rename(columns={"campaign": "_selected_campaign"})
    )

    result = df.merge(selected, on=keys, how="left")

    result = result[
        result["campaign"] == result["_selected_campaign"]
    ].copy()

    return result.drop(
        columns=["_priority", "_selected_campaign"],
        errors="ignore"
    )


# ---------------------------------------------------------
# 3. CHARGER LES METRIQUES YOLO
# ---------------------------------------------------------

def load_yolo():

    means = read_csv(YOLO_MEAN)
    global_metrics = read_csv(YOLO_GLOBAL)

    for df in [means, global_metrics]:

        if df.empty:
            continue

        if "sequence" not in df.columns:
            if "dataset" in df.columns:
                df["sequence"] = df["dataset"].map(detect_sequence)
            else:
                df["sequence"] = None
        else:
            df["sequence"] = df["sequence"].map(detect_sequence)

        if "checkpoint" in df.columns:
            df["checkpoint"] = df["checkpoint"].map(detect_checkpoint)

        for col in ["gop", "width", "height"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    return means, global_metrics


def attach_yolo(repeats, means, global_metrics):

    keys = ["sequence", "gop", "width", "height", "checkpoint"]

    df = repeats.copy()

    # Métriques des images reconstruites
    if not means.empty and "map50_mean" in means.columns:

        cols = keys + ["map50_mean", "map50_std"]
        cols = [c for c in cols if c in means.columns]

        y = means[cols].drop_duplicates(keys)

        df = df.merge(y, on=keys, how="left")

    else:
        df["map50_mean"] = np.nan
        df["map50_std"] = np.nan

    # Référence : images originales
    df["original_map50_mean"] = np.nan
    df["original_map50_std"] = np.nan

    if (
        not global_metrics.empty
        and "variant" in global_metrics.columns
        and "map50" in global_metrics.columns
    ):

        original = global_metrics[
            global_metrics["variant"].astype(str).str.lower().str.contains(
                "original|orig", regex=True
            )
        ].copy()

        if not original.empty:

            baseline = (
                original.groupby("sequence")["map50"]
                .agg(["mean", "std"])
                .reset_index()
            )

            baseline = baseline.rename(columns={
                "mean": "original_map50_mean",
                "std": "original_map50_std"
            })

            df = df.drop(
                columns=["original_map50_mean", "original_map50_std"]
            ).merge(baseline, on="sequence", how="left")

    df["target_map50"] = (
        df["original_map50_mean"] * TARGET_RATIO
    )

    df["meets_target"] = (
        df["map50_mean"] >= df["target_map50"]
    )

    return df


# ---------------------------------------------------------
# 4. CALCULS TEMPS ET ENERGIE
# ---------------------------------------------------------

def derive_metrics(df):

    df = df.copy()

    cols = [
        "seq_bitrate_payload_bps",
        "enc_time_sum_s",
        "dec_time_sum_s",
        "enc_energy_cpu_pkg_gross_sum_j",
        "dec_energy_cpu_pkg_gross_sum_j",
        "enc_n_frames",
        "dec_n_frames",
        "n_energy_reportable",
    ]

    df = numeric(df, cols)

    df["time_enc_dec_s"] = (
        df["enc_time_sum_s"] + df["dec_time_sum_s"]
    )

    df["energy_cpu_pkg_enc_dec_j"] = (
        df["enc_energy_cpu_pkg_gross_sum_j"]
        + df["dec_energy_cpu_pkg_gross_sum_j"]
    )

    nframes = df["n_frames_observed"]

    nframes = nframes.fillna(df["enc_n_frames"])
    nframes = nframes.where(
        nframes > 0, df["dec_n_frames"]
    )

    df["n_frames_for_energy"] = nframes

    df["energy_cpu_pkg_j_per_frame"] = (
        df["energy_cpu_pkg_enc_dec_j"]
        / df["n_frames_for_energy"].replace(0, np.nan)
    )

    return df


# ---------------------------------------------------------
# 5. TABLEAU SYNTHETIQUE PAR CONFIGURATION
# ---------------------------------------------------------

def aggregate_configs(df):

    keys = [
        "sequence", "gop", "width", "height",
        "checkpoint", "config_id", "campaign"
    ]

    grouped = df.groupby(keys, dropna=False)

    result = grouped.agg(
        n_repeats=("repeat", "nunique"),

        bitrate_mean_bps=("seq_bitrate_payload_bps", "mean"),
        bitrate_std_bps=("seq_bitrate_payload_bps", "std"),

        time_mean_s=("time_enc_dec_s", "mean"),
        time_std_s=("time_enc_dec_s", "std"),

        energy_cpu_pkg_mean_j_per_frame=(
            "energy_cpu_pkg_j_per_frame", "mean"
        ),
        energy_cpu_pkg_std_j_per_frame=(
            "energy_cpu_pkg_j_per_frame", "std"
        ),

        n_repeats_energy_reportable=(
            "n_energy_reportable",
            lambda x: int(
                (pd.to_numeric(x, errors="coerce").fillna(0) > 0).sum()
            )
        ),
    ).reset_index()

    yolo_cols = keys + [
        "map50_mean",
        "map50_std",
        "original_map50_mean",
        "original_map50_std",
        "target_map50",
        "meets_target"
    ]

    yolo_cols = [c for c in yolo_cols if c in df.columns]

    yolo = df[yolo_cols].drop_duplicates(keys)

    return result.merge(yolo, on=keys, how="left")


# ---------------------------------------------------------
# 6. FIGURES
# ---------------------------------------------------------

def save_plot(path):

    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_group(data, folder, sequence, group_name, variable):

    folder.mkdir(parents=True, exist_ok=True)

    if data.empty:
        return

    d = data.copy()

    # Libellés des configurations
    if variable == "resolution":
        labels = [
            f"{int(r.width)}x{int(r.height)}"
            for r in d.itertuples()
        ]

    elif variable == "checkpoint":
        labels = d["checkpoint"].astype(str).tolist()

    else:
        labels = [
            f"GOP{int(x)}" for x in d["gop"]
        ]

    # FIGURE 1 : précision vs débit
    valid = d.dropna(
        subset=["map50_mean", "bitrate_mean_bps"]
    )

    if not valid.empty:

        plt.figure(figsize=(7, 5))

        plt.errorbar(
            valid["bitrate_mean_bps"] / 1e6,
            valid["map50_mean"] * 100,
            xerr=valid["bitrate_std_bps"] / 1e6,
            yerr=valid["map50_std"] * 100,
            fmt="o",
            capsize=4
        )

        for _, r in valid.iterrows():

            if variable == "resolution":
                label = f"{int(r.width)}x{int(r.height)}"
            elif variable == "checkpoint":
                label = str(r.checkpoint)
            else:
                label = f"GOP{int(r.gop)}"

            plt.annotate(
                label,
                (r["bitrate_mean_bps"] / 1e6, r["map50_mean"] * 100),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8
            )

        plt.xlabel("Débit payload moyen (Mbit/s)")
        plt.ylabel("mAP@0.5 (%)")
        plt.title(f"{sequence} - {group_name}: précision vs débit")
        plt.grid(alpha=0.25)

        save_plot(folder / "01_precision_vs_debit.png")

    # FIGURE 2 : précision vs énergie CPU Package
    energy = d.dropna(
        subset=[
            "map50_mean",
            "energy_cpu_pkg_mean_j_per_frame"
        ]
    )

    if not energy.empty:

        plt.figure(figsize=(7, 5))

        plt.errorbar(
            energy["energy_cpu_pkg_mean_j_per_frame"],
            energy["map50_mean"] * 100,
            xerr=energy["energy_cpu_pkg_std_j_per_frame"],
            yerr=energy["map50_std"] * 100,
            fmt="o",
            capsize=4
        )

        plt.xlabel(
            "Énergie CPU Package encodage + décodage (J/image)"
        )
        plt.ylabel("mAP@0.5 (%)")
        plt.title(f"{sequence} - {group_name}: précision vs énergie")
        plt.grid(alpha=0.25)

        save_plot(
            folder / "02_precision_vs_energie_cpu_package.png"
        )

    # FIGURE 3 : temps encodage + décodage
    time_data = d.dropna(subset=["time_mean_s"])

    if not time_data.empty:

        if variable == "resolution":
            xlabels = [
                f"{int(r.width)}x{int(r.height)}"
                for r in time_data.itertuples()
            ]
        elif variable == "checkpoint":
            xlabels = time_data["checkpoint"].astype(str).tolist()
        else:
            xlabels = [
                f"GOP{int(x)}" for x in time_data["gop"]
            ]

        plt.figure(figsize=(7, 5))

        plt.bar(
            range(len(time_data)),
            time_data["time_mean_s"]
        )

        plt.xticks(
            range(len(time_data)),
            xlabels,
            rotation=20
        )

        plt.ylabel("Temps encodage + décodage (s)")
        plt.title(f"{sequence} - {group_name}: temps")
        plt.grid(axis="y", alpha=0.25)

        save_plot(folder / "03_temps_encodage_decodage.png")


# ---------------------------------------------------------
# 7. ANALYSES COMPLEMENTAIRES
# ---------------------------------------------------------

def export_components(components, outdir):

    if components.empty:
        return

    folder = outdir / "composants"
    folder.mkdir(parents=True, exist_ok=True)

    components.to_csv(
        folder / "composants_disponibles.csv",
        index=False,
        encoding="utf-8-sig"
    )

    if {
        "component",
        "time_profiler_s_mean"
    }.issubset(components.columns):

        table = components.groupby(
            "component"
        )["time_profiler_s_mean"].mean().dropna()

        if not table.empty:

            plt.figure(figsize=(8, 5))
            table.sort_values().plot(kind="barh")

            plt.xlabel("Temps profilé moyen (s)")
            plt.title("Décomposition temporelle par composant")
            plt.grid(axis="x", alpha=0.25)

            save_plot(
                folder / "decomposition_temps_composants.png"
            )

    # Ne jamais attribuer une énergie si les lignes ne sont pas reportables.
    required = {
        "component",
        "energy_cpu_pkg_gross_j_mean",
        "n_energy_reportable"
    }

    if required.issubset(components.columns):

        eligible = components[
            pd.to_numeric(
                components["n_energy_reportable"],
                errors="coerce"
            ).fillna(0) > 0
        ]

        if not eligible.empty:

            energy = eligible.groupby(
                "component"
            )["energy_cpu_pkg_gross_j_mean"].mean().dropna()

            if not energy.empty:

                plt.figure(figsize=(8, 5))
                energy.sort_values().plot(kind="barh")

                plt.xlabel("Énergie CPU Package attribuée (J)")
                plt.title(
                    "Énergie par composant - lignes reportables uniquement"
                )
                plt.grid(axis="x", alpha=0.25)

                save_plot(
                    folder / "decomposition_energie_composants.png"
                )


def export_frame_analyses(frames, outdir):

    if frames.empty:
        return

    folder = outdir / "complementaires"
    folder.mkdir(parents=True, exist_ok=True)

    frames.to_csv(
        folder / "mesures_par_image.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Variabilité temporelle entre images
    if {"frame", "time_task_s"}.issubset(frames.columns):

        frame_time = frames.groupby(
            ["sequence_detected", "frame"]
        )["time_task_s"].agg(
            ["mean", "std", "count"]
        ).reset_index()

        frame_time.to_csv(
            folder / "variabilite_temps_par_image.csv",
            index=False,
            encoding="utf-8-sig"
        )

    # Comparaison I/P : seulement si les types sont clairement identifiés
    type_col = None

    if "type_observed" in frames.columns:
        type_col = "type_observed"
    elif "type" in frames.columns:
        type_col = "type"

    if type_col:

        temp = frames.copy()

        temp["type_normalise"] = (
            temp[type_col].astype(str).str.upper().str.strip()
        )

        temp["type_normalise"] = temp["type_normalise"].replace({
            "I_FRAME": "I",
            "P_FRAME": "P",
            "IFRAME": "I",
            "PFRAME": "P"
        })

        ip = temp[
            temp["type_normalise"].isin(["I", "P"])
        ].copy()

        if not ip.empty:

            measures = [
                c for c in [
                    "payload_bytes",
                    "time_task_s",
                    "time_encode_s",
                    "time_decode_s",
                    "energy_cpu_pkg_gross_j"
                ]
                if c in ip.columns
            ]

            if measures:

                table = ip.groupby(
                    ["sequence_detected", "type_normalise"]
                )[measures].agg(
                    ["mean", "std", "count"]
                )

                table.to_csv(
                    folder / "comparaison_images_I_P.csv",
                    encoding="utf-8-sig"
                )


# ---------------------------------------------------------
# 8. CREATION DES 12 GROUPES
# ---------------------------------------------------------

def build_groups(configs, outdir):

    report = []

    for sequence in ["S2", "S3", "S4", "V5"]:

        video = configs[
            configs["sequence"] == sequence
        ].copy()

        definitions = [

            (
                "A_resolution_GOP4_base1",
                "resolution",
                video[
                    (video["gop"] == 4)
                    & (video["checkpoint"] == "base_1")
                ],
                ["768x432", "512x288", "384x216"]
            ),

            (
                "B_checkpoint_GOP4_768x432",
                "checkpoint",
                video[
                    (video["gop"] == 4)
                    & (video["width"] == 768)
                    & (video["height"] == 432)
                ],
                ["base_1", "base_3", "base_4"]
            ),

            (
                "C_GOP_base1_768x432",
                "gop",
                video[
                    (video["checkpoint"] == "base_1")
                    & (video["width"] == 768)
                    & (video["height"] == 432)
                ],
                [2, 4, 8]
            ),
        ]

        for name, variable, subset, expected in definitions:

            group_dir = outdir / sequence / name
            group_dir.mkdir(parents=True, exist_ok=True)

            if variable == "resolution":

                present = set()

                for r in subset.itertuples():

                    if pd.notna(r.width) and pd.notna(r.height):
                        present.add(
                            f"{int(r.width)}x{int(r.height)}"
                        )

            elif variable == "checkpoint":

                present = set(
                    subset["checkpoint"].dropna().astype(str)
                )

            else:

                present = set(
                    pd.to_numeric(
                        subset["gop"], errors="coerce"
                    ).dropna().astype(int)
                )

            missing = [
                x for x in expected if x not in present
            ]

            subset.to_csv(
                group_dir / "tableau_configurations.csv",
                index=False,
                encoding="utf-8-sig"
            )

            plot_group(
                subset,
                group_dir,
                sequence,
                name,
                variable
            )

            report.append({
                "video": sequence,
                "groupe": name,
                "variable": variable,
                "n_configurations": len(subset),
                "variantes_attendues": ";".join(map(str, expected)),
                "variantes_disponibles": ";".join(
                    map(str, sorted(present, key=str))
                ),
                "variantes_manquantes": ";".join(
                    map(str, missing)
                ),
                "statut": (
                    "COMPLET"
                    if not missing
                    else "A_COMPLETER"
                )
            })

    report = pd.DataFrame(report)

    report.to_csv(
        outdir / "bilan_12_groupes_et_experiences_manquantes.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return report


# ---------------------------------------------------------
# 9. PROGRAMME PRINCIPAL
# ---------------------------------------------------------

def main():

    if not RESULTS.exists():
        raise SystemExit(
            f"Dossier de résultats introuvable : {RESULTS}"
        )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    outdir = RESULTS / f"ARTICLE_ANALYSE_{stamp}"

    # Ne jamais écraser un dossier existant
    outdir.mkdir(parents=True, exist_ok=False)

    print("\n===== VCM-ENERGYMAP : ANALYSE ARTICLE =====")
    print("Sortie :", outdir)

    repeats, frames, components = collect_campaigns()

    print("Répétitions collectées :", len(repeats))
    print("Lignes de mesures par image :", len(frames))
    print("Lignes de composants :", len(components))

    repeats = remove_duplicate_campaigns(repeats)

    repeats = derive_metrics(repeats)

    means, global_metrics = load_yolo()

    repeats = attach_yolo(
        repeats,
        means,
        global_metrics
    )

    configs = aggregate_configs(repeats)

    # Exports centraux
    repeats.to_csv(
        outdir / "repetitions_mesures_et_yolo.csv",
        index=False,
        encoding="utf-8-sig"
    )

    configs.to_csv(
        outdir / "synthese_configurations.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Configurations atteignant 90 % de la référence originale
    target = configs[
        configs["meets_target"] == True
    ].copy()

    target.to_csv(
        outdir / "configurations_atteignant_cible_precision.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Les 12 groupes
    group_report = build_groups(configs, outdir)

    # Analyses complémentaires
    export_components(components, outdir)
    export_frame_analyses(frames, outdir)

    # Audit final
    audit = {
        "date_generation": stamp,
        "campagnes": [str(x) for x in CAMPAIGNS],
        "nombre_repetitions": int(len(repeats)),
        "nombre_configurations": int(len(configs)),
        "nombre_configurations_avec_map50": int(
            configs["map50_mean"].notna().sum()
        ),
        "nombre_configurations_avec_reference_originale": int(
            configs["original_map50_mean"].notna().sum()
        ),
        "nombre_groupes": int(len(group_report)),
        "groupes_complets": int(
            (group_report["statut"] == "COMPLET").sum()
        ),
        "groupes_a_completer": int(
            (group_report["statut"] == "A_COMPLETER").sum()
        ),
        "seuil_precision": (
            f"{TARGET_RATIO:.0%} du mAP50 original moyen de la même vidéo"
        ),
        "perimetre_energie": (
            "CPU Package, encodage + decodage, par image"
        ),
        "avertissement_energie": (
            "Les mesures CPU Package ne représentent pas l'énergie totale "
            "de la machine. Vérifier energy_reportable et "
            "energy_resolution_status avant toute affirmation de validation."
        ),
        "avertissement_puissance": (
            "Une puissance moyenne E/T n'est pas une courbe temporelle P(t). "
            "Une courbe temporelle exige des échantillons horodatés."
        ),
        "lecture_seule": True
    }

    with open(
        outdir / "audit_execution.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            audit,
            f,
            indent=2,
            ensure_ascii=False
        )

    readme = """
VCM-ENERGYMAP - DOSSIER D'ANALYSE ARTICLE
=========================================

Ce dossier a été créé à partir des résultats expérimentaux existants.

Aucune expérience n'a été lancée.
Aucun résultat source n'a été modifié.

FICHIERS PRINCIPAUX
-------------------
synthese_configurations.csv
    Synthèse moyenne des configurations.

repetitions_mesures_et_yolo.csv
    Résultats individuels des répétitions et métriques YOLO.

bilan_12_groupes_et_experiences_manquantes.csv
    Couverture des 12 groupes et variantes à compléter.

configurations_atteignant_cible_precision.csv
    Configurations atteignant 90 % du mAP50 original de la vidéo.

audit_execution.json
    Informations de couverture et limites méthodologiques.

DOSSIERS PAR VIDEO
------------------
S2, S3, S4 et V5 :
    A_resolution_GOP4_base1
    B_checkpoint_GOP4_768x432
    C_GOP_base1_768x432

IMPORTANT
---------
Une résolution ou une configuration manquante n'est pas une erreur.
Elle est listée dans le bilan pour planifier une expérience complémentaire.

Les mesures d'énergie concernent le CPU Package et non toute la machine.
Ne pas présenter une énergie comme entièrement validée sans vérifier
les indicateurs de reportabilité et de résolution.
"""

    (outdir / "LISEZ_MOI.txt").write_text(
        readme,
        encoding="utf-8"
    )

    print("\n========== ANALYSE TERMINEE ==========")
    print("Configurations :", len(configs))
    print("Répétitions :", len(repeats))
    print("Groupes prévus :", len(group_report))
    print(
        "Groupes complets :",
        (group_report["statut"] == "COMPLET").sum()
    )
    print(
        "Groupes à compléter :",
        (group_report["statut"] == "A_COMPLETER").sum()
    )

    print("\nDossier final :")
    print(outdir)

    print("\nAucune expérience lancée.")
    print("Aucun fichier source modifié.")


if __name__ == "__main__":
    main()
