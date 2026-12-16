CAMION


thibaut mon petit
# Dataset de déchets fusionné (RealWaste + TrashNet)

Projet Ydays 2026-2027 : classification d'images de déchets pour le recyclage.

Le dossier `merged/` contient **7 257 images** réparties en **9 classes**, au format ImageFolder :

```
merged/
  train/<Classe>/*.jpg        5 803 images
  validation/<Classe>/*.jpg     727 images
  test/<Classe>/*.jpg           727 images
  metadata.csv                une ligne par image : split, classe, source, fichier d'origine
  report.txt                  comptes par classe et par source, doublons retirés
```

Classes : Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash, Vegetation.

Chaque nom de fichier commence par sa source (`realwaste__…` ou `trashnet__…`).

## Comment il a été construit

`merge_datasets.py` fait la fusion :

- Les classes TrashNet sont renommées vers celles de RealWaste (`trash` devient `Miscellaneous Trash`). Food Organics, Textile Trash et Vegetation n'existent que dans RealWaste.
- 22 doublons sont retirés. Quand la même image avait deux étiquettes différentes, les deux copies sont retirées.
- Le découpage 80 / 10 / 10 est fait séparément pour chaque source et chaque classe (seed 42), donc le test contient des images des deux sources.

Options : `--mode organic` fusionne Food Organics et Vegetation, `--mode 6` garde seulement les 6 classes communes.

## Utilisation

```python
from datasets import load_dataset
ds = load_dataset("imagefolder", data_files={s: f"merged/{s}/**" for s in ("train", "validation", "test")})
```

`train.py` fine-tune `google/vit-base-patch16-224-in21k` sur ce dossier (`--smoke-test` pour un essai rapide).
Premier résultat (10 époques) : 95 % de précision sur le test (RealWaste 95,2 %, TrashNet 96,0 %).

## Sources et licence

- **RealWaste** : S. Single, S. Iranmanesh, R. Raad, *RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning*, Information 14(12), 633, 2023. https://www.mdpi.com/2078-2489/14/12/633. Licence **CC BY-NC-SA 4.0**.
- **TrashNet** : G. Thung et M. Yang, https://github.com/garythung/trashnet (licence MIT), récupéré via la copie Kaggle « Garbage classification ».

Comme il contient des images RealWaste, **ce dataset fusionné est distribué sous CC BY-NC-SA 4.0** : usage non commercial seulement, en citant les sources ci-dessus, et toute version modifiée doit garder la même licence.
