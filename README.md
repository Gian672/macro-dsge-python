# Business-Cycle Models in Python: RBC, Copper-Exporting SOE and NK with a Credit Spread

Python implementations of three linearized macro models, solved with a general
**Klein (2000) / Blanchard–Kahn QZ solver** written from scratch. The package
checks the Blanchard–Kahn conditions, computes policy functions and impulse
responses, and includes tests against hand-derived benchmarks.

| Model | What it shows |
|---|---|
| **RBC (social planner)** | Saddle-path solution, eigenvalues of the 3×3 system, propagation of a TFP shock through capital |
| **Two-sector small open economy exporting copper** | Resource-movement effect (Dutch disease): a copper boom pulls labor out of the domestic sector, while the current account absorbs the windfall |
| **New Keynesian model with a credit spread** | A spread shock behaves like a demand shock; Taylor-principle determinacy; how much of the shock the policy rule offsets |

## Results

### 1. RBC model: 1% TFP shock

Calibration: α = 1/3, β = 0.995, δ = 0.025, ρ = 0.979, steady-state hours N = 1/3.

- Eigenvalues of the system: **0.9558, 0.979, 1.0515**. One unstable root and one jump variable (consumption), so the saddle-path solution is unique.
- Policy function: **c = 0.5115 a + 0.5343 k**
- Law of motion for capital: **k′ = 0.0920 a + 0.9558 k**

On impact, investment rises 3.7%, output 1.4% and consumption 0.5%: households smooth consumption and invest most of the windfall.

![RBC](figures/rbc_tfp_irf.png)

### 2. Copper-exporting small open economy

The model has two sectors, domestic goods and copper, that share one labor market. Households trade foreign bonds subject to a debt-elastic premium (Schmitt-Grohé & Uribe, 2003).

Calibration: β = 0.995, α = 1/3, Frisch elasticity of 1, copper income equal to 20% of GDP, ψ = 0.001.

| Impact response (%) | Copper price +10% | Domestic TFP +1% |
|---|---:|---:|
| Domestic employment N_Y | −4.85 | +1.06 |
| Mining employment N_X | +25.15 | −1.94 |
| Domestic output Y | −3.24 | +1.71 |
| Copper output X | +16.76 | −1.29 |
| Consumption C | +0.47 | +0.19 |
| GDP, current prices | +2.76 | +1.11 |
| GDP, constant prices | +0.76 | +1.11 |
| Current account (% of GDP) | +2.29 | +0.92 |

The copper boom makes the country richer through prices, but real GDP barely moves because labor only reallocates between sectors. The TFP shock is a genuine productivity gain.

![Copper shock](figures/soe_copper_irf.png)
![TFP shock](figures/soe_tfp_irf.png)

### 3. New Keynesian model with a credit spread

Calibration: σ = 1, β = 0.995, χ = 1, κ = 0.1275, φπ = 1.5, φx = 0.125, ρs = 0.9. The shock is a 25 bp increase in the spread.

- Two complex roots with modulus 1.231, matching the two jump variables, so the equilibrium is determinate.
- With φπ = 0.8 the solver raises an indeterminacy error. This is the Taylor principle at work.
- On impact, the output gap falls 0.148 pp, inflation 0.361 pp and the policy rate 0.560 pp.
- The rule offsets about 94% of the spread, so the borrowing rate still rises.

![NK spread](figures/nk_spread_irf.png)

## How to run

```bash
pip install -r requirements.txt
python scripts/run_all.py   # prints the results above and saves the figures
pytest                      # benchmark tests
```

## Structure

```
dsge/
  solver.py        Klein/Blanchard–Kahn QZ solver and impulse responses
  rbc.py           RBC model
  soe_copper.py    Two-sector copper-exporting small open economy
  nk_spread.py     New Keynesian model with a credit spread
scripts/run_all.py Results and figures
tests/             Checks against analytical results
```

## Authors

- **Gianmarco Felix Rosales Loza**: Universidad del Pacífico, Economics
- **Alonso Fidel Malpartida Pomalaza**: Universidad del Pacífico, Economics

The models and their analytical derivations come from our joint work in Macroeconomics III at Universidad del Pacífico (2026-II, Prof. Álvaro J. Pinzón). The Python implementation is an independent extension of that work. It contains code and results only, not course materials.

## License

MIT
