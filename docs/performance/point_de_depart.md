# Point de départ : `xtabond2` contre pyxtabond2 0.0.4 (plan D.3.2)

Mesuré le 2026-12-05 sur Intel64 Family 6 Model 142 Stepping 10, GenuineIntel, 8 fils. Stata : Stata 17 MP (processors: 1 / machine: 8), `xtabond2 3.7.2 9 February 2025`. Python 3.12.10, NumPy 2.5.5, code de la branche `refonte` identique à 0.0.4 pour les nombres.

Modèle (GMM système, panel simulé `validation/data.py`) : `xtabond2 y L.y x w, gmm(y x, lag(2 .)) iv(w) [collapse] [twostep robust]`. Temps de l'estimation seule, données en mémoire ; médiane de 5 répétitions (3 au-delà de N = 1 000), entre crochets le plus court et le plus long. Gain = Stata / Python (> 1 : Python plus rapide). Reproduire : `validation/bench_cases.py`.

| N | T | collapse | estimation | Stata (s) | Python (s) | gain | mémoire Python |
|---:|---:|:---:|---|---:|---:|---:|---:|
| 200 | 10 | non | un pas | 0.060 [0.057-0.060] | 0.183 [0.128-0.365] | 0.33 | 0.21 Go |
| 200 | 10 | non | deux pas robuste | 0.097 [0.096-0.100] | 0.204 [0.190-0.305] | 0.47 | 0.21 Go |
| 200 | 10 | oui | un pas | 0.033 [0.032-0.033] | 0.210 [0.119-0.680] | 0.16 | 0.19 Go |
| 200 | 10 | oui | deux pas robuste | 0.036 [0.035-0.038] | 0.130 [0.119-0.150] | 0.28 | 0.19 Go |
| 200 | 20 | non | un pas | 0.751 [0.625-0.772] | 1.327 [0.849-6.990] | 0.57 | 0.36 Go |
| 200 | 20 | non | deux pas robuste | 1.999 [1.668-2.920] | 2.589 [1.542-6.988] | 0.77 | 0.37 Go |
| 200 | 20 | oui | un pas | 0.120 [0.115-0.152] | 0.201 [0.173-0.311] | 0.60 | 0.21 Go |
| 200 | 20 | oui | deux pas robuste | 0.207 [0.189-0.249] | 0.213 [0.187-0.249] | 0.97 | 0.21 Go |
| 1000 | 10 | non | un pas | 0.477 [0.414-0.508] | 1.212 [0.986-2.624] | 0.39 | 0.30 Go |
| 1000 | 10 | non | deux pas robuste | 0.916 [0.735-1.158] | 1.889 [1.221-4.104] | 0.48 | 0.31 Go |
| 1000 | 10 | oui | un pas | 0.168 [0.136-0.261] | 0.907 [0.831-1.091] | 0.19 | 0.23 Go |
| 1000 | 10 | oui | deux pas robuste | 0.158 [0.155-0.162] | 1.029 [0.961-1.203] | 0.15 | 0.23 Go |
| 1000 | 20 | non | un pas | 2.724 [2.537-2.987] | 6.903 [4.683-13.7] | 0.39 | 1.07 Go |
| 1000 | 20 | non | deux pas robuste | 6.428 [6.380-6.616] | 10.5 [6.864-15.6] | 0.61 | 1.08 Go |
| 1000 | 20 | oui | un pas | 0.327 [0.325-0.335] | 1.601 [1.262-1.938] | 0.20 | 0.33 Go |
| 1000 | 20 | oui | deux pas robuste | 0.397 [0.395-0.402] | 2.278 [1.654-2.662] | 0.17 | 0.33 Go |
| 5000 | 10 | non | un pas | 1.181 [1.171-1.182] | 13.6 [10.3-20.5] | 0.09 | 1.13 Go |
| 5000 | 10 | non | deux pas robuste | 2.318 [2.184-2.371] | 19.9 [16.3-29.8] | 0.12 | 1.13 Go |
| 5000 | 10 | oui | un pas | 0.566 [0.563-0.567] | 13.9 [10.6-14.6] | 0.04 | 0.76 Go |
| 5000 | 10 | oui | deux pas robuste | 0.672 [0.668-0.672] | 18.5 [14.2-20.8] | 0.04 | 0.76 Go |
| 5000 | 20 | non | un pas | 15.0 [14.3-15.6] | 43.7 [39.6-80.2] | 0.34 | 5.34 Go |
| 5000 | 20 | non | deux pas robuste | 37.8 [35.5-38.8] | 77.4 [66.5-88.3] | 0.49 | 5.35 Go |
| 5000 | 20 | oui | un pas | 2.527 [1.828-2.785] | 23.9 [20.1-29.1] | 0.11 | 1.63 Go |
| 5000 | 20 | oui | deux pas robuste | 2.541 [2.188-2.733] | 34.7 [29.7-42.0] | 0.07 | 1.63 Go |
| 10000 | 10 | non | un pas | 2.920 [2.465-3.252] | 37.8 [37.0-53.7] | 0.08 | 2.92 Go |
| 10000 | 10 | non | deux pas robuste | 4.979 [4.684-5.506] | 56.8 [55.1-71.0] | 0.09 | 2.92 Go |
| 10000 | 10 | oui | un pas | 1.179 [1.155-1.190] | 35.6 [33.8-46.1] | 0.03 | 2.18 Go |
| 10000 | 10 | oui | deux pas robuste | 1.599 [1.455-1.681] | 53.9 [51.2-61.2] | 0.03 | 2.18 Go |
| 10000 | 20 | non | un pas | 31.1 [27.6-34.6] | 128.6 [125.4-131.9] | 0.24 | 10.15 Go |
| 10000 | 20 | non | deux pas robuste | 69.9 [65.7-73.8] | 187.5 [180.3-194.7] | 0.37 | 10.92 Go |
| 10000 | 20 | oui | un pas | 3.825 [3.491-3.980] | 123.8 [89.3-158.3] | 0.03 | 4.93 Go |
| 10000 | 20 | oui | deux pas robuste | 4.475 [4.447-4.636] | 196.3 [116.5-276.2] | 0.02 | 4.93 Go |

Les répétitions Python regroupent 2 passes de la grille faites à des moments où la charge de la machine différait (jusqu'à un facteur 2 sur les petits N) : d'où des écarts larges entre crochets. Le rapport Stata / Python sous une même charge est celui de la mesure appariée ci-dessous.

## Constats

- Python est plus lent que Stata dans 32 configurations sur 32 ; gain le plus faible 0.023 (`N10000_T20_c_2r`), le plus élevé 0.97 (`N200_T20_c_2r`).
- De N = 1 000 à N = 10 000 (T = 10, collapse, deux pas robuste), Python est multiplié par 52 et Stata par 10 : le coût de 0.0.4 croît plus vite que N (masques booléens par unité, plan F.2.1).
- Pic mémoire Python : 10.9 Go (N = 10000, T = 20, sans collapse) ; la matrice des instruments est empilée en entier, en dense.
- Cibles du plan (F.5.2) : ≥ 1× partout demande de gagner jusqu'à un facteur 44 ; ≥ 5× dès N ≥ 2 000 demande jusqu'à un facteur 219.

## Mesure appariée (plan D.3.3)

Un ajustement Stata puis un ajustement Python, en alternance, pour que les deux voient la même charge de la machine (`tools/paired_bench.ps1`). Médianes.

| configuration | répétitions | Stata (s) | Python (s) | gain |
|---|---:|---:|---:|---:|
| `N1000_T10_nc_2r` | 5 | 1.178 | 2.137 | 0.551 |
| `N5000_T10_c_2r` | 5 | 1.668 | 22.3 | 0.075 |
| `N10000_T10_c_2r` | 5 | 3.604 | 83.6 | 0.043 |
