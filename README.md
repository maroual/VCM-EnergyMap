# VCM-EnergyMap

**Cartographie énergétique d'une chaîne de compression vidéo orientée vers la détection d'objets.**

## 1. Présentation

VCM-EnergyMap est un projet expérimental consacré à la caractérisation énergétique d'une chaîne de compression vidéo destinée aux tâches de vision par ordinateur.

L'objectif est d'étudier l'influence de plusieurs paramètres de fonctionnement sur :

- La qualité de reconstruction vidéo ;
- Le débit et le coût de compression ;
- Les performances de détection d'objets ;
- Les temps d'encodage et de décodage ;
- La consommation énergétique du processeur.

Le projet vise à établir une cartographie énergétique reproductible d'une chaîne VCM, avant toute optimisation.

Le modèle de compression de base est conservé sans réentraînement ni optimisation dans le cadre des expériences présentées.

## 2. Chaîne expérimentale

La chaîne étudiée comprend les étapes suivantes :

1. Lecture des images originales ;
2. Prétraitement ;
3. Encodage avec le codec VCM ;
4. Transmission ou stockage du flux compressé ;
5. Décodage et reconstruction des images ;
6. Détection d'objets avec YOLOv5 ;
7. Mesure des performances, des temps et de l'énergie.

Les résultats permettent de comparer les performances de détection sur les images originales et reconstruites.

L'énergie de YOLOv5 est mesurée directement dans le pipeline expérimental V6.1, avec la même méthode de mesure énergétique que celle utilisée pour les autres étapes de la chaîne.

## 3. Paramètres étudiés

Les expériences font varier notamment :

- La séquence vidéo ;
- La résolution ;
- Le GOP (Group of Pictures) ;
- Le checkpoint du modèle de compression ;
- Les caractéristiques du contenu vidéo, notamment le mouvement et la densité des objets.

Les configurations utilisent plusieurs séquences et résolutions afin d'étudier l'influence de ces facteurs sur le comportement de la chaîne.

## 4. Environnement matériel et logiciel

Environnement de référence utilisé pour les expériences :

| Élément | Configuration |
|---|---|
| Système | Windows 11 |
| Processeur | Intel Core i5-6300U |
| GPU | Exécution CPU, sans NVIDIA |
| Mémoire RAM | Environ 8 Go |
| Python | 3.10.11 |
| PyTorch | 2.4.1+cpu |
| Torchvision | 0.19.1+cpu |
| NumPy | 1.24.4 |

Les résultats énergétiques doivent être interprétés en tenant compte de cette plateforme matérielle.

## 5. Installation

### 5.1. Cloner le dépôt

Ouvrir PowerShell et exécuter :

```powershell
git clone https://github.com/maroual/VCM-EnergyMap.git
cd VCM-EnergyMap
```

### 5.2. Créer l'environnement Python

```powershell
py -3.10 -m venv svc_env_hp
.\svc_env_hp\Scripts\Activate.ps1
```

Si PowerShell bloque l'activation de l'environnement, exécuter :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\svc_env_hp\Scripts\Activate.ps1
```

### 5.3. Installer les dépendances

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Le fichier `requirements.txt` regroupe les dépendances Python utilisées par le projet, avec une configuration PyTorch CPU.

### 5.4. Vérifier l'installation

```powershell
python --version

python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA disponible:', torch.cuda.is_available())"

python -c "import torchvision, numpy; print('Torchvision:', torchvision.__version__); print('NumPy:', numpy.__version__)"
```

L'exécution de référence est réalisée sur CPU.

## 6. Préparation des modèles et des données

### 6.1. Modèle VCM : checkpoints Base Layer

Les checkpoints du modèle de compression ne sont pas inclus dans le dépôt GitHub. Ils doivent être téléchargés séparément depuis le dossier Google Drive suivant :

**[Télécharger les checkpoints VCM – Google Drive](https://drive.google.com/drive/folders/1F9TnUgYBxja9DnRT6jgGdZb2EMEsNnvr)**

Les fichiers utilisés dans les expériences sont :

- `checkpoint_base_1.pth.tar`
- `checkpoint_base_3.pth.tar`
- `checkpoint_base_4.pth.tar`

Après téléchargement, créer l'arborescence suivante à la racine du projet :

```text
VCM-EnergyMap/
└── checkpoints/
    └── base/
        ├── checkpoint_base_1.pth.tar
        ├── checkpoint_base_3.pth.tar
        └── checkpoint_base_4.pth.tar
```

Les fichiers doivent conserver exactement leurs noms afin que les scripts puissent les retrouver.

### 6.2. Détecteur YOLOv5

Le détecteur utilisé est **YOLOv5s**, exécuté sur CPU.

Le fichier de poids `yolov5s.pt` doit être obtenu séparément et placé à l'emplacement attendu par la configuration du projet.

Les poids préentraînés ne sont pas inclus dans ce dépôt.

Les paramètres de détection utilisés dans le protocole expérimental comprennent notamment :

- Taille d'image : 640 ;
- Seuil de confiance : 0,25 ;
- Seuil IoU pour la NMS : 0,45 ;
- Classes évaluées : person et car.

### 6.3. Données vidéo

Les séquences et les annotations nécessaires aux expériences doivent être préparées localement.

Les données vidéo ne sont pas incluses dans le dépôt GitHub. Leur organisation doit respecter les chemins et la structure attendus par les fichiers de configuration.

## 7. Configurations expérimentales

Trois fichiers YAML définissent les campagnes expérimentales du projet.

### 7.1. Campagne GOP 2, 4 et 8 — 60 configurations

Fichier :

`experiment_config_visdrone_GOP2_4_8_512x288_r8.yaml`

Cette campagne comprend 60 configurations expérimentales, avec :

- GOP 2, 4 et 8 ;
- Résolutions 768×432, 384×216 et 512×288 ;
- Séquences S2, S3, S4 et V5 ;
- Checkpoints `base_1`, `base_3` et `base_4` ;
- 8 répétitions par configuration.

Exemple d'exécution d'une configuration :

```powershell
python ".\experiment3_frame_components_v61_integrated.py" `
    --config ".\experiment_config_visdrone_GOP2_4_8_512x288_r8.yaml" `
    --id "V5_G02_512x288_base_1" `
    --run
```

### 7.2. Campagne VisDrone GLOBAL — 36 configurations

Fichier :

`experiment_config_visdrone_GLOBAL_36_r8.yaml`

Cette campagne comprend 36 configurations expérimentales, avec :

- Séquences S2, S3 et S4 ;
- GOP 4 et 8 ;
- Résolutions 768×432 et 384×216 ;
- Checkpoints `base_1`, `base_3` et `base_4` ;
- 8 répétitions par configuration.

Exemple d'exécution d'une configuration :

```powershell
python ".\experiment3_frame_components_v61_integrated.py" `
    --config ".\experiment_config_visdrone_GLOBAL_36_r8.yaml" `
    --id "S2_G04_768x432_base_1" `
    --run
```

### 7.3. Campagne S1/V52 — 12 configurations

Fichier :

`experiment_config_v52_8frames_8repeats.yaml`

Cette campagne comprend 12 configurations expérimentales, avec :

- GOP 4 et 8 ;
- Résolutions 768×432 et 384×216 ;
- Checkpoints `base_1`, `base_3` et `base_4` ;
- 8 images par configuration ;
- 8 répétitions.

Exemple d'exécution d'une configuration :

```powershell
python ".\experiment3_frame_components_v61_integrated.py" `
    --config ".\experiment_config_v52_8frames_8repeats.yaml" `
    --id "S1_G04_768x432_base_1" `
    --run
```

**Remarque :** les identifiants indiqués dans les exemples doivent être vérifiés avec `--list` pour le fichier YAML correspondant avant l'exécution. Ils ne remplacent pas les identifiants réellement définis dans la configuration.

### 7.4. Configurations internes du codec

Le fichier `base_codec.py` charge directement les trois configurations suivantes :

| Fichier YAML | Rôle |
|---|---|
| `config/DVC_motion.yml` | Configuration du codage du mouvement |
| `config/CANF_motion_predprior.yml` | Configuration du codage du mouvement conditionnel |
| `config/CANF_inter_coder.yml` | Configuration du codage inter-image résiduel |

Ces trois fichiers sont utilisés directement par le chemin d'exécution du `BaseLayerCodec`.

Les autres fichiers YAML présents dans le dossier `config/` sont conservés comme configurations complémentaires :

- `config/ANFIC_motion.yml`
- `config/CANF_inter_coder_Lite.yml`
- `config/CANF_motion_predprior_Lite.yml`

Leur utilisation dans le runner expérimental actuel n'est pas confirmée.

## 8. Compilation sous Windows

Certaines extensions peuvent nécessiter un compilateur C++.

L'environnement de référence utilise Visual Studio Build Tools et MSVC.

Après installation des outils de compilation, initialiser l'environnement x64 dans chaque nouvelle session PowerShell :

```powershell
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\2026\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 && set'
```

Vérifier la disponibilité du compilateur :

```powershell
where.exe cl
cl
```

Le chemin exact de Visual Studio peut varier selon l'installation locale.

## 9. Organisation du projet

Les principaux fichiers du projet sont :

```text
VCM-EnergyMap/
│
├── README.md
├── requirements.txt
│
├── experiment3_frame_components_v61_integrated.py
├── exp_config_v51.py
│
├── experiment_config_visdrone_GOP2_4_8_512x288_r8.yaml
├── experiment_config_visdrone_GLOBAL_36_r8.yaml
├── experiment_config_v52_8frames_8repeats.yaml
│
├── base_codec.py
├── entropy_codec.py
├── Models.py
├── PWCNet.py
├── SDCNet.py
├── Utils.py
│
├── config/
│   ├── DVC_motion.yml
│   ├── CANF_motion_predprior.yml
│   ├── CANF_inter_coder.yml
│   ├── ANFIC_motion.yml
│   ├── CANF_inter_coder_Lite.yml
│   └── CANF_motion_predprior_Lite.yml
│
├── energy_profiling.py
├── energy_profiling_v51.py
├── energy_profiling_v52.py
├── profiling.py
│
├── v6_energy_v61.py
├── v6_profiling.py
├── v6_encoder_profiler.py
├── v6_decoder_profiler.py
│
├── calculate_map_precision_all_configs.py
├── analyse_puissance_multi_niveaux_vcm.py
├── generate_complete_vcm_energymap_article_v2.py
├── generate_8_comparison_figures_visdrone.py
│
├── test_base_profiled.py
├── models/
├── utils/
├── util/
│
├── checkpoints/
│   └── base/
│
├── videos_5/
│
└── results/
    └── VCM_EnergyMap/
```

Cette arborescence présente les principaux éléments du projet. Certains dossiers dépendent de la préparation locale des données et des modèles.

## 10. Exécution des expériences

### 10.1. Script principal

Le script principal d'exécution et de mesure est :

```text
experiment3_frame_components_v61_integrated.py
```

Il utilise la configuration Python `exp_config_v51.py`, qui charge les paramètres expérimentaux définis dans le fichier YAML sélectionné.

Le moteur de mesure énergétique utilisé est V6.1.

Le script assure notamment :

- L'encodage des images avec le codec VCM ;
- Le décodage et la reconstruction ;
- La mesure des temps et de l'énergie du codec ;
- L'inférence YOLOv5 sur les images originales ;
- L'inférence YOLOv5 sur les images reconstruites ;
- L'enregistrement des mesures expérimentales.

### 10.2. Afficher les configurations disponibles

Pour afficher les identifiants disponibles, sélectionner le fichier YAML souhaité :

```powershell
python ".\experiment3_frame_components_v61_integrated.py" `
    --config ".\experiment_config_visdrone_GOP2_4_8_512x288_r8.yaml" `
    --list
```

### 10.3. Vérifier une configuration

Exemple avec la configuration `V5_G02_512x288_base_1` :

```powershell
python ".\experiment3_frame_components_v61_integrated.py" `
    --config ".\experiment_config_visdrone_GOP2_4_8_512x288_r8.yaml" `
    --id "V5_G02_512x288_base_1" `
    --probe
```

Cette commande vérifie la préparation de la configuration et la compatibilité des éléments nécessaires à l'expérience.

### 10.4. Effectuer une simulation sans lancer l'expérience

```powershell
python ".\experiment3_frame_components_v61_integrated.py" `
    --config ".\experiment_config_visdrone_GOP2_4_8_512x288_r8.yaml" `
    --id "V5_G02_512x288_base_1" `
    --dry_run
```

Cette commande permet de vérifier les paramètres et les sorties prévues sans effectuer toute l'expérience.

### 10.5. Vérifier le compteur énergétique

```powershell
python ".\experiment3_frame_components_v61_integrated.py" `
    --id "V5_G02_512x288_base_1" `
    --check_energy `
    --check_seconds 20
```

Cette vérification permet de contrôler le fonctionnement du compteur énergétique avant les mesures expérimentales.

### 10.6. Lancer une expérience

Après les vérifications :

```powershell
python ".\experiment3_frame_components_v61_integrated.py" `
    --config ".\experiment_config_visdrone_GOP2_4_8_512x288_r8.yaml" `
    --id "V5_G02_512x288_base_1" `
    --run
```

Pour lancer plusieurs configurations, utiliser les options `--ids` et `--batch` conformément aux identifiants définis dans le fichier YAML sélectionné.

## 11. Mesure énergétique

La mesure énergétique repose sur l'interface Windows EMI et le compteur matériel RAPL du processeur.

Le canal principal étudié est :

```text
RAPL_Package0_PKG
```

Il représente l'énergie du package CPU, et non la consommation électrique totale de l'ordinateur.

Les mesures sont utilisées pour étudier l'énergie associée aux différentes étapes de la chaîne expérimentale, notamment le codec et l'inférence YOLOv5.

Les canaux DRAM, PP0 et PP1 peuvent également être exploités comme informations complémentaires lorsqu'ils sont disponibles.

Les résultats V6.1 utilisent l'énergie CPU Package brute, sans soustraction d'une consommation de repos. Les éventuelles estimations énergétiques de la mémoire doivent être distinguées des mesures matérielles directes.

## 12. Analyse des résultats et génération des figures

Les principaux scripts d'analyse et de visualisation sont :

| Script | Rôle dans le dépôt |
|---|---|
| `calculate_map_precision_all_configs.py` | Calcule les métriques de détection, notamment la précision, le rappel et les valeurs mAP, pour évaluer l'effet de la compression sur YOLOv5. |
| `analyse_puissance_multi_niveaux_vcm.py` | Analyse les mesures énergétiques des différentes configurations VCM et de YOLOv5. |
| `generate_complete_vcm_energymap_article_v2.py` | Produit l'analyse complète des résultats et les visualisations destinées à l'article VCM-EnergyMap, notamment les courbes précision-débit, précision-énergie et les décompositions temporelles et énergétiques. |
| `generate_8_comparison_figures_visdrone.py` | Génère huit figures comparatives spécifiques aux expériences VisDrone du groupe `exp3_visdrone_GLOBAL_36_r8`. |

### 12.1. Ordre général d'analyse

Après l'exécution des expériences, le traitement des résultats suit l'ordre général suivant.

**Étape 1 – Calcul des métriques de détection**

```powershell
python calculate_map_precision_all_configs.py
```

Cette étape calcule les métriques de détection à partir des images originales et reconstruites et des annotations correspondantes.

**Étape 2 – Analyse énergétique**

```powershell
python analyse_puissance_multi_niveaux_vcm.py
```

Cette étape traite les mesures énergétiques disponibles pour les différentes configurations.

**Étape 3 – Analyse complète et génération des figures de l'article**

```powershell
python generate_complete_vcm_energymap_article_v2.py
```

Ce script exploite notamment les fichiers de mesures YOLOv5 `yolo_energy_measurements.csv` et les résultats expérimentaux disponibles pour produire les tableaux et les figures de l'analyse complète.

**Étape 4 – Génération des huit figures VisDrone**

```powershell
python generate_8_comparison_figures_visdrone.py
```

Ce script génère huit figures pour le groupe de résultats VisDrone `exp3_visdrone_GLOBAL_36_r8`. Il utilise le chemin de résultats défini dans son code ; il faut donc vérifier ce chemin si les résultats sont stockés dans un autre dossier.

Les scripts d'analyse doivent disposer des résultats expérimentaux nécessaires. Leurs chemins d'entrée et de sortie doivent correspondre à l'organisation des résultats et aux paramètres définis dans leurs fichiers de configuration.

Les figures permettent notamment de distinguer :

- Le codec VCM ;
- YOLOv5 sur les images originales ;
- YOLOv5 sur les images reconstruites.

Les résultats doivent être interprétés en fonction des configurations effectivement exécutées.

## 13. Reproductibilité

Pour faciliter la reproductibilité, il est nécessaire de conserver :

- La version des dépendances ;
- Les configurations YAML utilisées ;
- Les checkpoints exacts ;
- Les paramètres d'exécution ;
- Les résultats bruts ;
- Les informations relatives à la plateforme matérielle.

Les expériences doivent être exécutées dans des conditions matérielles et logicielles documentées.

Les modèles préentraînés, les checkpoints et les jeux de données doivent être préparés séparément avant l'exécution.

## 14. Licence et attribution

Ce projet s'appuie sur des composants et travaux logiciels antérieurs, notamment des éléments du codec SVC et de YOLOv5.

Les licences et notices des composants d'origine doivent être conservées et respectées. Le présent dépôt ne signifie pas que les droits sur les composants tiers sont transférés au projet.

## 15. Auteur et dépôt

Dépôt GitHub :

https://github.com/maroual/VCM-EnergyMap