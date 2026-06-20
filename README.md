# GLFT Market Making

Implémentation Python reproductible de l’article de **Olivier Guéant,
Charles-Albert Lehalle et Joaquin Fernandez-Tapia**, *Dealing with the
Inventory Risk: A solution to the market making problem* (2013).

Le dépôt couvre la chaîne complète décrite dans l’article:

- solution exacte à horizon fini sous contrainte d’inventaire (propositions 1-2, théorème 1);
- limite asymptotique par vecteur propre et approximation gaussienne (théorème 2, proposition 3);
- extensions avec dérive et impact de marché/adverse selection (propositions 4-5);
- calibration de la volatilité, de la dérive et des intensités `A exp(-k delta)`;
- simulation des prix, exécutions, cash, inventaire et P&L;
- backtest sur trades avec arrondi au tick et rafraîchissement périodique;
- reproduction des figures théoriques 1 à 8;
- CLI, tests automatisés et workflow GitHub Actions.

> Ce code est un projet de recherche et d’enseignement, pas un système de
> trading de production ni un conseil en investissement.

## Installation

```bash
git clone https://github.com/your-user/glft-market-making.git
cd glft-market-making
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
pytest
```

Python 3.10 ou plus récent est requis.

## Démarrage rapide

```python
from glft_market_making import GLFTModel, ModelParameters

params = ModelParameters(
    sigma=0.3, A=0.9, k=0.3, gamma=0.01,
    Q=30, horizon=600,
)
model = GLFTModel(params)

quote = model.quote(time=0, inventory=5, mid_price=100)
print(quote.bid_price, quote.ask_price, quote.spread)
```

Avec les paramètres de la figure 1 de l’article, l’inventaire nul donne une
demi-fourchette proche de `3.313` ticks.

## Modèle

Le prix de référence suit

```text
dS_t = mu dt + sigma dW_t
```

et les intensités d’exécution sont

```text
lambda^b(delta) = lambda^a(delta) = A exp(-k delta).
```

Le market maker maximise l’utilité CARA terminale de son mark-to-market,
avec `q` contraint à `[-Q, Q]`. Pour `q = -Q`, l’ask est désactivé; pour
`q = Q`, le bid est désactivé. Le système HJB non linéaire devient le système
linéaire

```text
v'(t) = M v(t),     v(T) = 1,
M[q,q] = (k gamma sigma^2 / 2) q^2 - k mu q,
M[q,q+1] = M[q+1,q] = -eta exp(-k xi / 2),
eta = A (1 + gamma/k)^(-(1 + k/gamma)).
```

Les distances optimales sont obtenues par ratios voisins de `v`. Le solveur
travaille en logarithmes avec décalage spectral pour rester stable lorsque
`T` est grand. La dérivation complète et les conventions sont dans
[docs/model.md](docs/model.md).

## CLI

Calcul des quotes exacte, asymptotique et approchée:

```bash
glft-mm quotes --sigma .3 --A .9 --k .3 --gamma .01 \
  --Q 30 --horizon 600 --time 0 --inventory 5 --mid 100
```

Simulation de 1 000 trajectoires:

```bash
glft-mm simulate --sigma .3 --A .9 --k .3 --gamma .01 \
  --Q 30 --horizon 600 --dt .1 --paths 1000 --seed 42 \
  --output artifacts/monte_carlo.csv
```

Reproduction des figures:

```bash
glft-mm figures --output artifacts/figures
```

Calibration et backtest:

```bash
glft-mm calibrate-price prices.csv --timestamp timestamp --price mid_price
glft-mm calibrate-intensity exposures.csv
glft-mm backtest trades.csv --sigma .3 --A .9 --k .3 --gamma .01 \
  --Q 30 --horizon 600 --tick-size .01 --refresh 1 \
  --output artifacts/backtest.csv
```

Les schémas CSV attendus sont détaillés dans [docs/data.md](docs/data.md).

## Limites assumées

- Les tailles d’ordre sont constantes, comme dans l’article.
- La simulation est une discrétisation par rafraîchissement des intensités;
  choisir `dt` tel que `max(lambda) * dt` reste faible.
- Le backtest suit la convention de la section 7: une transaction au-dessus
  de l’ask ou en dessous du bid exécute entièrement l’ordre. Il ne modélise
  ni priorité de file, ni latence, ni exécutions partielles.
- Les données France Telecom utilisées pour les figures 9 à 11 ne sont pas
  publiées avec l’article. Le moteur permet de rejouer des données équivalentes,
  mais le dépôt ne prétend pas reproduire ces trois figures sans leurs données.
- `A` et `k` devraient en pratique dépendre de l’état du carnet et du spread;
  le modèle de base les suppose constants.

## Référence

O. Guéant, C.-A. Lehalle, J. Fernandez-Tapia (2013), “Dealing with the
Inventory Risk: A solution to the market making problem”, *Mathematics and
Financial Economics*, 7, 477-507. [arXiv:1105.3115](https://arxiv.org/abs/1105.3115),
[DOI:10.1007/s11579-012-0087-0](https://doi.org/10.1007/s11579-012-0087-0).

## Licence

Code sous licence MIT. L’article et les données de marché conservent leurs
propres droits.

