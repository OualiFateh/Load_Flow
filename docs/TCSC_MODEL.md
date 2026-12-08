# Modèle TCSC dans l'écoulement de puissance (module 1)

Code : `pyfacts/facts/tcsc.py` (loi X(α)) et `pyfacts/facts/tcsc_pf.py` (modèles NR).
Tests : `tests/test_tcsc_reactance.py`, `tests/test_tcsc_powerflow.py` (IEEE 14-bus).

## 1. Réactance physique X_TCSC(α)

Condensateur fixe X_C en parallèle avec un réacteur commandé par thyristors X_L
(X_C, X_L > 0, en p.u. base système). Loi à la fréquence fondamentale avec
interaction L-C pendant la conduction (Fuerte-Esquivel, Acha, Ambriz-Pérez,
IEEE Trans. Power Syst. 15(1), 2000) :

```
X(α) = -X_C + C1·[2(π-α) + sin 2(π-α)] - C2·cos²(π-α)·[ϖ·tan(ϖ(π-α)) - tan(π-α)]

X_LC = X_C·X_L / (X_C - X_L)      C1 = (X_C + X_LC)/π
C2   = 4·X_LC² / (π·X_L)          ϖ  = √(X_C/X_L)
```

* α = π : thyristors bloqués, X = -X_C (capacitif).
* α = π/2 : conduction pleine, X = +X_LC (L ‖ C, inductif).
* Résonances (X → ±∞) : ϖ(π-α) = (2k-1)π/2, soit α_res = π - (2k-1)π/(2ϖ).
  Il y en a autant que d'entiers k vérifiant α_res ≥ π/2 ; elles sont calculées,
  pas fixées à une valeur arbitraire (le visualiseur React existant fixait 142°).
* dX/dα est analytique (`tcsc_dreactance_dalpha`) et vérifié par différences finies.
* Inverse α(X) par bissection sur une branche monotone (`alpha_for_reactance`).

Une seconde loi `law="fc_tcr"` (condensateur fixe + susceptance TCR quasi-statique,
sans interaction harmonique) est fournie uniquement parce que c'est celle de
l'élément `tcsc` de pandapower : elle permet de valider le couplage NR/α contre
pandapower à 1e-6 près.

## 2. Trois représentations dans le NR

| Mode | Paramétrage | Ce qui change dans le NR |
|---|---|---|
| Réactance fixe | `TCSC(..., mode="fixed", alpha=… ou x=…)` | Ybus modifiée une fois (`modify_ybus`) |
| **Réactance variable** (variable d'état) | `mode="power_control", p_spec=…, state="x"` ou `"alpha"` | +1 inconnue (X ou α), +1 équation P_km = P_spec, Jacobienne augmentée |
| **PIM** (injections) | `mode="fixed", pim=True` | Ybus d'origine, injections ΔS_k, ΔS_m recalculées à chaque itération |

Chemin compensé : y(X) = 1 / (r + j(x_ligne + X)) si le TCSC est en série avec une
branche (`branch=`), ou y = 1/(jX) s'il est seul entre deux nœuds (`from_bus=`, `to_bus=`).

Jacobienne augmentée (état X ; pour α on multiplie par dX/dα) :

```
[ ∂P/∂θ   ∂P/∂|V|   ∂P/∂X ] [Δθ  ]     [ΔP      ]
[ ∂Q/∂θ   ∂Q/∂|V|   ∂Q/∂X ] [Δ|V|]  = -[ΔQ      ]
[ ∂G/∂θ   ∂G/∂|V|   ∂G/∂X ] [ΔX  ]     [G = P_km - P_spec]

∂S_k/∂X = j·ȳ²·(|V_k|² - V_k·V̄_m)     (dy/dX = -j·y²)
∂S_m/∂X = j·ȳ²·(|V_m|² - V_m·V̄_k)
```

PIM : ΔS_k = V_k·[Δy(V_k - V_m)]*, ΔS_m = V_m·[Δy(V_m - V_k)]*, Δy = y(X) - y₀,
passées au moteur comme injections spécifiées S_inj = -ΔS. La Jacobienne n'est pas
modifiée (PIM classique) : utile pour l'optimisation (module 3) car Ybus et sa
factorisation ne dépendent plus du réglage du TCSC.

Branchement : protocole "device" du moteur NR (`pyfacts/powerflow/devices.py`,
fil "Construire le moteur Newton-Raphson") : `modify_ybus`, `n_states`, `x0`,
`ybus_delta`, `injections`, `dS_dx`, `mismatch_rows`, `constraint_jac`, plus
`limit_states` (clipping, demandé au moteur) et `results` (post-traitement).

```python
from pyfacts.facts import TCSC, TCSCParameters
p = TCSCParameters(x_c=0.04, x_l=0.008)            # p.u.
tcsc = TCSC(p, ppc=case, branch=1, mode="power_control",
            state="alpha", alpha=np.radians(160), p_spec=0.95)
res = runpf(case, method="nr", devices=[tcsc])       # pyfacts.powerflow.runpf
tcsc.results(res.V, res.device_states[0])            # X, α, %compensation, Q_TCSC, pertes
```

## 3. Validation (IEEE 14-bus, TCSC sur la ligne 1-5)

| Test | Référence | Écart |
|---|---|---|
| Cas de base (moteur `pyfacts.powerflow`) | pandapower `runpp` | < 1e-6 p.u. |
| α fixe = 160°, modèle Ybus et PIM | pandapower avec x_ligne + X(α) | < 1e-6 p.u. |
| Contrôle P (état X et état α, extrémité from/to) | P atteint à 1e-9 ; même point que pandapower à X trouvé | < 1e-6 p.u. |
| État α, loi fc_tcr, TCSC seul entre nœud auxiliaire et nœud 5 | élément `tcsc` pandapower (α, X, tensions) | < 1e-6 p.u., α à 1e-5° |
| ∂S/∂X, ∂G/∂θ, ∂G/∂|V|, ∂G/∂X | différences finies | rel. 1e-6 |
| Consigne inatteignable (1,5 p.u.) | — | état bloqué en butée, signalé par `at_limit` |

## 4. Hypothèses (à valider)

* H1. α ∈ [π/2, π] mesuré depuis le passage à zéro de la tension du condensateur (convention Acha).
* H2. X_C, X_L en p.u. sur la base système ; X signé, négatif = capacitif.
* H3. Régime permanent fondamental ; harmoniques et pertes du TCSC négligées (R_TCSC = 0).
* H4. En contrôle de puissance, seule la branche capacitive est utilisée par défaut :
  α ∈ [α_res + 1°, π - 1°] et X ≥ -0,8·x_ligne (garde contre la résonance série du chemin).
  À α = π, dX/dα = 0 : la colonne α de la Jacobienne s'annule, d'où la marge de 1°.
* H5. Le P contrôlé est mesuré à une extrémité du chemin (from ou to), shunt de ligne inclus.
* H6. TCSC refusé sur une branche transformateur (prise ≠ 1 ou déphasage).
* H7. Pas de gestion automatique des butées (consigne bloquée → l'état reste en butée
  et le NR ne converge pas ; pas encore de bascule type PV→PQ).
* H8. PIM implémenté pour un réglage fixe seulement ; sa dépendance en V n'est pas
  mise dans la Jacobienne (convergence un peu plus lente, même solution).
* H9. Départ plat : le moteur fait un pré-solve avec les états figés (sinon V_k = V_m
  annule ∂P_km/∂X pour un TCSC seul).

## 5. Suite

* `PFResult.s_from/s_to` du moteur ne voient pas le TCSC (Yf/Yt d'origine) : utiliser
  `TCSC.results()` pour le transit de la branche compensée.
* Gestion des butées (bascule de contrôle), plusieurs TCSC, SSSC (source de tension série).
* Courbes X(α) et zone de résonance pour le module 4.
