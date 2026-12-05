# Bloc F : performance de pyxtabond2 face à `xtabond2`

Les chiffres complets sont dans `apres_F.md` (grille de 32 configurations et mesure appariée) et `point_de_depart.md` (avant le bloc F). Les deux sont générés par `python -m validation.bench_cases report [--stage F]`. Ce document résume ce qui a changé et pourquoi.

## Résultat

| configuration | avant F (s) | après F (s) | Stata (s) | gain sur Stata |
|---|---:|---:|---:|---:|
| `N200_T10_c_2r` | 0.130 | 0.018 | 0.036 | 2.0 |
| `N1000_T10_nc_2r` | 1.89 | 0.056 | 0.916 | 16.4 |
| `N5000_T10_c_2r` | 18.5 | 0.107 | 0.672 | 6.3 |
| `N10000_T10_c_2r` | 53.9 | 0.250 | 1.599 | 6.4 |
| `N5000_T20_nc_2r` | 77.4 | 1.29 | 37.8 | 29.4 |
| `N10000_T20_nc_2r` | 187 | 4.39 | 69.9 | 15.9 |
| `N10000_T20_c_2r` | 196 | 0.655 | 4.475 | 6.8 |

Médianes de la grille. La mesure appariée, où chaque estimation Stata alterne avec une estimation Python sous la même charge, donne un gain de 2,8 à 25,3 sur ces sept configurations.

Les deux cibles du plan (F.5.2) sont atteintes sur les 32 configurations :

- **au moins 1× partout** : le gain le plus faible est 2,0, à N = 200 ;
- **au moins 5× dès N ≥ 2 000** : le gain le plus faible est 5,1, pour `N5000_T10_c_1`.

Le pic mémoire passe de 10,9 Go à 2,7 Go pour N = 10 000, T = 20 sans collapse.

Les résultats numériques n'ont pas bougé. À chaque commit, les 75 cas Stata concordent, et la base de référence de l'API (A.5.6) ne s'écarte nulle part de plus de 1e-10 en relatif ou 1e-20 en absolu.

## Goulots au départ

Profil F.1.1, avec N = 3 000 et T = 10 :

| composante | part du temps |
|---|---:|
| tests AR | 52 % |
| deux pas | 14 % |
| W1 | 10 % |
| accumulation de S | 9 % |

Toutes ces composantes bouclaient sur les unités avec des masques booléens, d'où un coût quadratique en N : de N = 1 000 à N = 10 000, le temps Python était multiplié par 52, celui de Stata par 10.

## Optimisations

### Corrections algorithmiques

- **Sommes par unité en noyaux Numba** (F.2.1). W1, S et le terme D de Windmeijer sont calculés par `weighted_group_sums` et `block_h_product`, en `prange` sur les unités.
- **Tests AR(l) sur une grille unités × périodes.** Il n'y a plus de boucle par unité.
- **Empilement du système en une passe d'index** (F.2.2).
- **Instruments de toutes les unités remplis en un seul appel** (F.3.4).
- **Allocation de Z.** Z est alloué une fois et rempli bloc par bloc, sans `np.hstack`.
- **Lignes complètes et colonnes non nulles de Z.** Elles sont trouvées en noyaux (`complete_rows`, `nonzero_columns`) et copiées une seule fois.
- **Différences de Hansen sur les sous-matrices du modèle complet** (F.2.4). Les matrices S, A1, X'Z et Z'y sont formées une fois. Les résidus de tous les modèles restreints passent ensuite par Z en un seul produit.
- **Z creux sans collapse.** Z'Z et Z'HZ ne parcourent que les entrées non nulles quand la densité de Z est sous 10 %.
- **Produits calculés une fois par ajustement.** X'Z, Z'y, la S robuste et A1 sont réutilisés par les tests.
- **Produits Z'v regroupés.** Z'e1, Z'e2 et les vecteurs AR sont calculés en un seul produit matriciel. OpenBLAS exécute un produit matrice × vecteur sur un seul fil, mais utilise tous les fils dès deux colonnes : 27 ms contre 11 ms pour Z de 370 000 × 40.

### Parallélisme (F.4.1)

Entre deux noyaux, les threads OpenMP de Numba attendaient en boucle active. Cette attente était la principale surcharge des petits ajustements (27 ms contre 41 ms à N = 200).

`OMP_WAIT_POLICY=PASSIVE` est désormais posé par défaut avant l'import de Numba. Une valeur définie par l'utilisateur est respectée.

### Écartées

- **Cholesky pour inverser S** (F.2.5). L'inverse de S pèse 0,3 à 0,6 % d'un ajustement, et ce choix aurait changé les derniers bits de tous les résultats.
- **Cache des blocs H_g par motif de périodes** (F.2.3). H n'est jamais formée par unité.
- **X'Z et Z'y en un seul produit.** Sommer Z'y dans un autre ordre déplace la statistique de Wald d'un cas à S singulière (`unbalanced/sys_cluster_region`) de 1,6e-10.

## Ce qui reste

Profil de l'état final, en part du temps d'un ajustement :

| composante | `N10000_T20_c_2r` (0,66 s) | `N10000_T20_nc_2r` (2,7 s) |
|---|---:|---:|
| construction de Z | 14 % | 10 % |
| W1 | 13 % | 14 % |
| empilement | 13 % | |
| colonnes nulles et rang | 12 % | 17 % |
| différences de Hansen | | 11 % |
| non attribué (objets de résultats, pandas) | 20 % | 25 % |

À N = 200, le temps se concentre dans la préparation du panel par pandas et dans les objets de résultats. Le calcul lui-même y est négligeable.

## Reproduire

```
python -m validation.bench_cases do                  # données et do-files
python -m validation.bench_cases python --stage F    # grille Python
powershell -File tools\paired_bench.ps1 -Stage F     # mesure appariée (Stata, PowerShell)
python -m validation.bench_cases report --stage F    # apres_F.md et .json
python -m pytest -m bench tests/bench                # non-régression de vitesse
```

La machine de mesure est un portable Intel i7-8650U à 8 fils, avec Stata 17 MP. D'une passe à l'autre, les temps varient d'environ 30 % à cause de la chauffe. Les médianes de la grille sont prises sur 3 à 5 répétitions.

Deux configurations ont été remesurées une fois la machine au repos : `N5000_T10_nc_1` et `N10000_T20_c_1`. Leur première passe avait des répétitions allant du simple au quintuple.
