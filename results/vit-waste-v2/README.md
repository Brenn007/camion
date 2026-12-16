# Résultats : vit-waste-v2 (16/12/2026)

Entraînement avec `train.py` (boucle PyTorch), valeurs par défaut : `google/vit-base-patch16-224-in21k`, 10 époques, batch 32, lr 5e-5, label smoothing 0,1.
Lancé sur le Mac d'Alexis (Apple M5, MPS), durée 80 min.

| | Précision |
|---|---|
| Meilleure validation (époque 10) | 94,9 % |
| **Test (727 images)** | **96,3 %** |
| Test RealWaste (476) | 95,8 % |
| Test TrashNet (251) | 97,2 % |

Classe la plus faible : Miscellaneous Trash (F1 0,90). Toutes les autres entre 0,94 et 0,98.
Pour comparaison, la version précédente (Trainer Hugging Face, 25/11) faisait 95,0 % au test.

Fichiers : `history.json` (perte et précision par époque), `test_report.json` (détail par classe, par source, matrice de confusion), `train.log` (journal complet).
Le modèle lui-même (environ 340 Mo) n'est pas dans le dépôt : il est sur le Mac d'Alexis, dans `runs/vit-waste-v2/best`.
