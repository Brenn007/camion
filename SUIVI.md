# Suivi du projet CAMION — tri des déchets par classification d'images

Projet Ydays 2026-2027 · Dépôt : https://github.com/Brenn007/camion
Dernière mise à jour : 16/12/2026

## Où en est le projet

| Élément | État | Détail |
|---|---|---|
| Dataset fusionné (RealWaste + TrashNet) | ✅ Fait | 7 257 images, 9 classes, découpage 80/10/10 (`merged/`) |
| Script de fusion | ✅ Fait | `merge_datasets.py` (modes 9 / organic / 6) |
| Script d'entraînement | ✅ Fait | `train.py` réécrit le 16/12 (boucle PyTorch, ViT téléchargé depuis le Hub) |
| Entraînement v2 | ✅ Fait | 96,3 % au test, sur le Mac d'Alexis |
| Modèle partagé | ⏳ À faire | Le modèle v2 (327 Mo) n'est que sur le Mac d'Alexis |
| Utilisation du modèle (prédiction) | ⏳ À faire | Pas encore de script de prédiction |

## Résultats des entraînements

| Version | Date | Modèle de départ | Époques | Validation | Test | RealWaste | TrashNet | Où est le modèle |
|---|---|---|---|---|---|---|---|---|
| v1 | 25/11/2026 | vit-base-patch16-224-in21k | 10 | — | 95,0 % | 95,2 % | 96,0 % | — |
| v2 | 16/12/2026 | vit-base-patch16-224-in21k | 10 | 94,9 % | **96,3 %** | 95,8 % | 97,2 % | Mac d'Alexis |

### Détail par classe (v2, test : 727 images)

| Classe | Précision | Rappel | F1 | Images |
|---|---|---|---|---|
| Glass | 0,978 | 0,989 | 0,984 | 92 |
| Paper | 0,991 | 0,972 | 0,981 | 108 |
| Vegetation | 1,000 | 0,955 | 0,977 | 44 |
| Metal | 0,967 | 0,975 | 0,971 | 120 |
| Food Organics | 0,932 | 1,000 | 0,965 | 41 |
| Cardboard | 0,976 | 0,942 | 0,959 | 86 |
| Plastic | 0,951 | 0,964 | 0,957 | 140 |
| Textile Trash | 0,912 | 0,969 | 0,939 | 32 |
| Miscellaneous Trash | 0,919 | 0,891 | **0,905** | 64 |

Point faible : **Miscellaneous Trash** (classe fourre-tout, la moins bien reconnue).

## À faire

| # | Tâche | Responsable | Priorité | État |
|---|---|---|---|---|
| 1 | Mettre le modèle v2 à disposition de l'équipe (Hub privé ou stockage partagé) | | Haute | ⏳ |
| 2 | Écrire un script de prédiction (`predict.py` : une image → une classe) | | Haute | ⏳ |
| 3 | Améliorer Miscellaneous Trash (plus d'images, analyser les confusions) | | Moyenne | ⏳ |
| 4 | Tester sur de vraies photos prises par l'équipe | | Moyenne | ⏳ |
| 5 | Comparer avec un modèle plus léger (pour un appareil embarqué) | | Basse | ⏳ |
| 6 | Mettre le README à jour (résultats v2, dossier `runs/`) | | Basse | ⏳ |

## Journal

| Date | Qui | Quoi |
|---|---|---|
| 25/11/2026 | Brenn | Dataset fusionné RealWaste + TrashNet, premier entraînement (95,0 %) |
| 16/12/2026 | Brenn | Réécriture de `train.py` |
| 16/12/2026 | Alexis | Entraînement v2 sur son Mac : 96,3 % au test (issue #1) |

## Légende

✅ Fait · 🔄 En cours · ⏳ À faire · ❌ Bloqué
