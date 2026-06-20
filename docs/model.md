# Dérivation et correspondance avec l’article

## État et contrôle

Le market maker cote `S^b = S - delta^b` et `S^a = S + delta^a`. Une
exécution au bid augmente l’inventaire d’une unité et diminue le cash de
`S^b`; une exécution à l’ask fait l’inverse. Les processus de comptage ont les
intensités `A exp(-k delta^b)` et `A exp(-k delta^a)`.

L’objectif à l’horizon `T` est

```text
sup E[-exp(-gamma (X_T + q_T S_T))].
```

Le changement de variable de la proposition 1 est

```text
u(t,x,q,s) = -exp(-gamma(x + qs)) v_q(t)^(-gamma/k).
```

Il transforme la HJB en `v'(t) = M v(t)`, avec `v_q(T)=1`. En présence
d’impact `xi`, la condition terminale devient `exp(-k xi q^2 / 2)` et le
mark-to-market du changement de variable contient `xi q^2 / 2`.

## Solution à horizon fini

Pour les inventaires ordonnés de `-Q` à `Q`:

```text
alpha = k gamma sigma^2 / 2
beta  = k mu
eta   = A (1 + gamma/k)^(-(1 + k/gamma))

M[q,q]   = alpha q^2 - beta q
M[q,q+1] = -eta exp(-k xi/2)
```

La proposition 2 donne `v(t) = exp(-M(T-t)) v(T)`. Les quotes sont

```text
delta^b(t,q) = log(v_q/v_(q+1))/k + log(1+gamma/k)/gamma + xi/2
delta^a(t,q) = log(v_q/v_(q-1))/k + log(1+gamma/k)/gamma + xi/2.
```

La quote qui augmenterait `|q|` au-delà de `Q` n’existe pas.

## Horizon infini

Lorsque l’horizon croît, les ratios de `v` convergent vers les ratios du
vecteur propre positif `f0` associé à la plus petite valeur propre de `M`.
`GLFTModel.asymptotic_quote` calcule exactement ces ratios.

La proposition 3 remplace le problème spectral discret par un oscillateur
harmonique continu. Son état fondamental gaussien fournit les approximations
fermées implémentées par `approximate_asymptotic_quote`. Avec

```text
C = sqrt((sigma^2 gamma)/(2 k A) * (1+gamma/k)^(1+k/gamma))
```

les distances sans impact ni dérive valent approximativement

```text
delta^b(q) = log(1+gamma/k)/gamma + (2q+1) C/2
delta^a(q) = log(1+gamma/k)/gamma - (2q-1) C/2.
```

La dérive décale les coefficients par `-mu/(gamma sigma^2)` au bid et son
opposé à l’ask. L’impact ajoute `xi/2` aux deux côtés et multiplie `C` par
`exp(k xi/4)`, conformément aux propositions 4 et 5.

## Stabilité numérique

La matrice réelle symétrique est diagonalée une seule fois. Pour un temps
restant `tau`, le code calcule

```text
exp(-(M-lambda_min I) tau) v(T)
```

puis réinjecte le facteur commun en espace logarithmique. Ce facteur s’annule
exactement dans les ratios servant aux quotes. Cette méthode évite les
overflow/underflow des exponentielles matricielles à horizon long.

