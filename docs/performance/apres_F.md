# Après le bloc F : `xtabond2` contre pyxtabond2 (plan F.5.2)

Mesuré le 2026-12-05 sur Intel64 Family 6 Model 142 Stepping 10, GenuineIntel, 8 fils. Stata : Stata 17 MP (processors: 1 / machine: 8), `xtabond2 3.7.2 9 February 2025`. Python 3.12.10, NumPy 2.5.5, code de la branche `refonte` à la fin du bloc F. Temps Stata de la grille : ceux du point de départ (même poste, même Stata).

Modèle (GMM système, panel simulé `validation/data.py`) : `xtabond2 y L.y x w, gmm(y x, lag(2 .)) iv(w) [collapse] [twostep robust]`. Temps de l'estimation seule, données en mémoire ; médiane de 5 répétitions (3 au-delà de N = 1 000), entre crochets le plus court et le plus long. Gain = Stata / Python (> 1 : Python plus rapide). Reproduire : `validation/bench_cases.py`.

| N | T | collapse | estimation | Stata (s) | Python (s) | gain | mémoire Python |
|---:|---:|:---:|---|---:|---:|---:|---:|
| 200 | 10 | non | un pas | 0.060 [0.057-0.060] | 0.018 [0.018-0.018] | 3.35 | 0.16 Go |
| 200 | 10 | non | deux pas robuste | 0.097 [0.096-0.100] | 0.035 [0.035-0.037] | 2.77 | 0.16 Go |
| 200 | 10 | oui | un pas | 0.033 [0.032-0.033] | 0.013 [0.013-0.014] | 2.47 | 0.16 Go |
| 200 | 10 | oui | deux pas robuste | 0.036 [0.035-0.038] | 0.018 [0.016-0.020] | 2.04 | 0.16 Go |
| 200 | 20 | non | un pas | 0.751 [0.625-0.772] | 0.221 [0.157-0.498] | 3.40 | 0.23 Go |
| 200 | 20 | non | deux pas robuste | 1.999 [1.668-2.920] | 0.158 [0.157-0.191] | 12.66 | 0.23 Go |
| 200 | 20 | oui | un pas | 0.120 [0.115-0.152] | 0.020 [0.020-0.020] | 6.00 | 0.17 Go |
| 200 | 20 | oui | deux pas robuste | 0.207 [0.189-0.249] | 0.024 [0.023-0.024] | 8.71 | 0.17 Go |
| 1000 | 10 | non | un pas | 0.477 [0.414-0.508] | 0.047 [0.042-0.093] | 10.11 | 0.19 Go |
| 1000 | 10 | non | deux pas robuste | 0.916 [0.735-1.158] | 0.056 [0.052-0.098] | 16.43 | 0.19 Go |
| 1000 | 10 | oui | un pas | 0.168 [0.136-0.261] | 0.024 [0.024-0.033] | 6.94 | 0.17 Go |
| 1000 | 10 | oui | deux pas robuste | 0.158 [0.155-0.162] | 0.029 [0.026-0.033] | 5.40 | 0.17 Go |
| 1000 | 20 | non | un pas | 2.724 [2.537-2.987] | 0.330 [0.286-0.841] | 8.26 | 0.43 Go |
| 1000 | 20 | non | deux pas robuste | 6.428 [6.380-6.616] | 0.647 [0.475-0.738] | 9.93 | 0.43 Go |
| 1000 | 20 | oui | un pas | 0.327 [0.325-0.335] | 0.055 [0.052-0.056] | 5.99 | 0.20 Go |
| 1000 | 20 | oui | deux pas robuste | 0.397 [0.395-0.402] | 0.070 [0.066-0.071] | 5.70 | 0.20 Go |
| 5000 | 10 | non | un pas | 1.181 [1.171-1.182] | 0.143 [0.138-0.154] | 8.27 | 0.33 Go |
| 5000 | 10 | non | deux pas robuste | 2.318 [2.184-2.371] | 0.216 [0.202-0.436] | 10.73 | 0.33 Go |
| 5000 | 10 | oui | un pas | 0.566 [0.563-0.567] | 0.112 [0.103-0.116] | 5.06 | 0.23 Go |
| 5000 | 10 | oui | deux pas robuste | 0.672 [0.668-0.672] | 0.107 [0.107-0.115] | 6.26 | 0.23 Go |
| 5000 | 20 | non | un pas | 15.0 [14.3-15.6] | 1.091 [1.039-1.903] | 13.78 | 1.45 Go |
| 5000 | 20 | non | deux pas robuste | 37.8 [35.5-38.8] | 1.287 [1.286-1.842] | 29.38 | 1.45 Go |
| 5000 | 20 | oui | un pas | 2.527 [1.828-2.785] | 0.305 [0.295-0.359] | 8.29 | 0.40 Go |
| 5000 | 20 | oui | deux pas robuste | 2.541 [2.188-2.733] | 0.329 [0.303-0.342] | 7.73 | 0.40 Go |
| 10000 | 10 | non | un pas | 2.920 [2.465-3.252] | 0.339 [0.321-0.385] | 8.62 | 0.50 Go |
| 10000 | 10 | non | deux pas robuste | 4.979 [4.684-5.506] | 0.377 [0.362-0.596] | 13.22 | 0.50 Go |
| 10000 | 10 | oui | un pas | 1.179 [1.155-1.190] | 0.196 [0.188-0.224] | 6.03 | 0.30 Go |
| 10000 | 10 | oui | deux pas robuste | 1.599 [1.455-1.681] | 0.250 [0.242-0.272] | 6.41 | 0.30 Go |
| 10000 | 20 | non | un pas | 31.1 [27.6-34.6] | 2.505 [2.075-2.828] | 12.43 | 2.71 Go |
| 10000 | 20 | non | deux pas robuste | 69.9 [65.7-73.8] | 4.386 [2.689-4.653] | 15.93 | 2.71 Go |
| 10000 | 20 | oui | un pas | 3.825 [3.491-3.980] | 0.592 [0.563-0.700] | 6.46 | 0.63 Go |
| 10000 | 20 | oui | deux pas robuste | 4.475 [4.447-4.636] | 0.655 [0.645-0.898] | 6.83 | 0.63 Go |

## Constats

- Gain le plus faible 2.04 (`N200_T10_c_2r`), le plus élevé 29.4 (`N5000_T20_nc_2r`), sur 32 configurations.
- Cible ≥ 1× partout : atteinte.
- Cible ≥ 5× dès N ≥ 2 000 : atteinte.
- Pic mémoire Python : 2.7 Go (N = 10000, T = 20, sans collapse).
- Mesure appariée (même charge) : gain de 2.78 à 25.3.

## Mesure appariée

Un ajustement Stata puis un ajustement Python, en alternance, pour que les deux voient la même charge de la machine (`tools/paired_bench.ps1`). Médianes.

| configuration | répétitions | Stata (s) | Python (s) | gain |
|---|---:|---:|---:|---:|
| `N200_T10_c_2r` | 5 | 0.040 | 0.014 | 2.782 |
| `N1000_T10_nc_2r` | 5 | 0.465 | 0.059 | 7.819 |
| `N5000_T10_c_2r` | 5 | 0.736 | 0.100 | 7.385 |
| `N10000_T10_c_2r` | 5 | 1.444 | 0.196 | 7.386 |
| `N5000_T20_nc_2r` | 5 | 36.0 | 1.758 | 20.473 |
| `N10000_T20_nc_2r` | 5 | 67.0 | 2.650 | 25.298 |
| `N10000_T20_c_2r` | 5 | 4.193 | 0.704 | 5.956 |
