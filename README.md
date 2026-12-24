# Détection des asynchronies patient-ventilateur par CNN 1D

*A 1D CNN (PyTorch) that classifies ventilator breaths as synchronous, premature cycling or delayed cycling from flow and airway pressure alone. 91.5% accuracy on unseen simulated runs.*

En ventilation assistée, le respirateur doit arrêter l'insufflation quand le patient cesse d'inspirer. S'il s'arrête trop tôt (**cyclage prématuré**) ou trop tard (**cyclage tardif**), le patient lutte contre la machine. Repérer ces décalages demande normalement de mesurer l'effort musculaire (Pmus), souvent par une sonde œsophagienne.

Ce projet les détecte à partir de deux signaux que tout respirateur affiche déjà : le débit et la pression des voies aériennes (Paw).

Projet de fin d'études de la licence Instrumentation et Maintenance Biomédicale (Institut Supérieur des Sciences de la Santé, Settat), réalisé pendant un stage chez SCRIM, Casablanca, en 2026. Le code a été revu et corrigé après la soutenance.

![Un cycle de chaque classe](results/exemples.png)

## Résultats

Moyenne sur 5 répartitions aléatoires. 20 % des simulations sont réservées au test, et aucune n'est vue à l'entraînement.

| Classe | Précision | Rappel | F1 |
|---|---|---|---|
| None (synchrone) | 0,857 | 0,827 | 0,840 |
| Premature | 0,847 | 0,932 | 0,887 |
| Delayed | 0,984 | 0,951 | 0,967 |

**Exactitude : 91,5 % ± 1,4** (50,4 % en prédisant toujours la classe majoritaire). F1 macro : 0,898 ± 0,015.

<img src="results/confusion.png" alt="Matrice de confusion" width="420">

## Méthode

1. **Découpage** : un cycle commence quand le débit lissé devient positif. Les oscillations autour de zéro sont écartées (pic inférieur à 0,2 L/s).
2. **Étiquetage** : la fin de l'insufflation est comparée à la fin de l'effort (Pmus < −1 cmH₂O), avec une tolérance de 0,1 s. Un cycle sans effort pendant l'insufflation est classé « None ».
3. **Entrée du modèle** : débit et Paw sur 500 points (5 s à 100 Hz). Pmus sert seulement à étiqueter et n'est jamais donnée au réseau.
4. **Modèle** : 3 blocs Conv1D + MaxPool (16, 32, 64 filtres), une couche dense de 128 neurones, dropout 0,5. Adam, 10 époques.

On obtient 47 417 cycles issus de 1 396 simulations : 26,4 % None, 23,8 % Premature, 49,8 % Delayed.

## Différence avec le mémoire

Le mémoire annonçait 96 % d'exactitude, sans aucun cycle « Delayed ». En reprenant le code, j'ai trouvé la cause :

```python
crossings = is_positive & ~is_positive.shift(1).fillna(False)
```

`shift(1)` produit une colonne de type `object`. L'opérateur `~` y calcule alors −1 et −2 au lieu de `True` et `False`, deux valeurs considérées comme vraies. Chaque point à débit positif devenait un début de cycle, et les segments conservés ne contenaient que l'expiration. Le cyclage tardif était donc impossible à observer.

| Version | Classes présentes | Répartition | Exactitude | Classe majoritaire |
|---|---|---|---|---|
| Mémoire, reproduit | 2 | par cycle | 95,8 % | 72,2 % |
| Corrigé | 3 | par cycle | 92,6 % | 49,8 % |
| **Corrigé** | **3** | **par simulation** | **91,5 %** | **50,4 %** |

Le chiffre corrigé est plus bas, mais il porte sur des cycles complets et sur les trois classes. L'ancien découpage reste disponible avec `--legacy`.

## Limites

- Les données sont **simulées**. Rien n'a été validé sur des patients : ce n'est pas un dispositif médical.
- Les étiquettes viennent de seuils (−1 cmH₂O, 0,1 s), pas d'une annotation par des cliniciens. Les cas proches des seuils sont ambigus.
- Les efforts inefficaces et les doubles déclenchements ne sont pas traités.

## Reproduire

Téléchargez l'archive `Waveforms` du [jeu de données 4TU](https://doi.org/10.4121/81220350-0f3d-4e0a-86cf-28c904a1cb09) (environ 725 Mo) et extrayez les fichiers CSV dans `data/Waveforms/`.

```bash
pip install -r requirements.txt
python -m unittest discover tests
python src/preprocessing.py
python src/train.py
python src/figures.py
```

L'entraînement a pris environ 4 minutes pour les 5 répartitions sur un GPU NVIDIA. Il fonctionne aussi sur processeur, plus lentement.

## Données et références

- **Données** : van Diepen A., Bakkes T. H. G. F., De Bie A. J. R., Turco S., Bouwman R. A., Woerlee P. H., Mischi M. *Simulated data from A Model-based Approach to Generating Annotated Pressure Support Waveforms*, version 2, 4TU.ResearchData, 2024. Licence CC BY 4.0. Elles ne sont pas redistribuées ici.
- **Article associé** : van Diepen A. et al. *A model-based approach to generating annotated pressure support waveforms*. J Clin Monit Comput 36, 1739-1752 (2022). [doi:10.1007/s10877-022-00822-4](https://doi.org/10.1007/s10877-022-00822-4)

## Auteur

Mohammed Lekchiri. Encadrement pédagogique : Pr. Aissam Lyazidi. Code sous licence MIT.
