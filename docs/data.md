# Formats de données

## Calibration du prix

CSV avec une ligne par observation:

```csv
timestamp,mid_price
2026-01-02T09:00:00.000Z,100.01
2026-01-02T09:00:00.250Z,100.00
```

Le timestamp peut aussi être numérique. Les unités obtenues pour `mu` et
`sigma` correspondent alors à l’unité de temps du timestamp.

## Calibration des intensités

Une ligne représente une quote observée à une distance donnée:

```csv
distance,exposure,fills
0.5,120.0,47
1.0,180.0,39
2.0,300.0,21
```

`exposure` est le temps total d’exposition et `fills` le nombre d’exécutions.
L’estimateur maximise la vraisemblance Poisson avec
`E[fills] = exposure * A * exp(-k * distance)`.

## Backtest

Par défaut:

```csv
timestamp,price,mid_price
2026-01-02T09:00:00.000Z,100.02,100.01
2026-01-02T09:00:00.100Z,100.00,100.01
```

Les lignes doivent être triées. Utiliser `--mid-column none` en l’absence de
mid-price; le dernier prix traité devient alors le prix de référence.
Les secondes écoulées doivent utiliser la même unité que `horizon`; après
l’horizon, les quotes terminales restent appliquées.
