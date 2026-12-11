# Modeles du prototype APOLLO

| Fichier | Utilisation |
| --- | --- |
| `damage.pt` | Poids ajustes du ResNet-18 U-Net sur VehiDE, taille d'entree de 160 px et seuils par classe |
| `fraud.joblib` | Pipeline scikit-learn ajuste sur les dossiers historiques |
| `fraud.json` | Ordre des entrees et seuil historique du modele de fraude |

Le chargeur de `damage.pt` recupere le premier bloc fige depuis les poids
[ResNet-18 ImageNet-1K V1 de TorchVision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
Le decodeur et les deux derniers blocs ont ete ajustes en FP32 sur le GPU
avec le [dataset VehiDE](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection).
Le prototype utilise le CPU pour analyser les photos.
Le pipeline de fraude vient du
[dataset historique de sinistres](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection).

Utiliser les fichiers de confiance identifies dans le
[guide de lancement](../README.md#tester-les-modeles-de-dommage-et-de-fraude).
La procedure d'entrainement et d'export est dans [training/README.md](../training/README.md).
