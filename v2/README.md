# Taskforce V2 — Substrate Intelligence

> **Intelligence physique : CPU=RAM=DISC | Hamiltonien | Hopfield | Landauer=0**

---

## Pourquoi V2 ?

Le paradigme classique (Von Neumann + GPU + Backprop + Tokens) atteint ses limites physiques :

| Problème classique | Cause | Solution V2 |
|---|---|---|
| Consommation énorme | Effacement de bits (Landauer) | Computation **réversible** → 0 chaleur |
| Bottleneck Von Neumann | CPU/RAM/Disque séparés | **Substrat unifié** : mémoire = calcul |
| O(n²) attention | Softmax quadratique | **Attention linéaire O(n)** |
| Backprop global | Gradient sur tout le réseau | **Forward-Forward** : local, biologique |
| GPU requis | Opérations denses massives | **Reservoir + Memristors** : analogique |

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   SUBSTRAT UNIFIÉ                    │
│              (CPU = RAM = DISC)                      │
│                                                      │
│  ┌───────────┐   ┌───────────┐   ┌───────────┐      │
│  │Hamiltonien│   │ Hopfield  │   │  Memristor│      │
│  │  Kernel   │   │ Substrate │   │  Crossbar │      │
│  │  H(q,p)   │   │ Attractors│   │   V=IR    │      │
│  └─────┬─────┘   └─────┬─────┘   └─────┬─────┘      │
│        │               │               │              │
│  ┌─────▼───────────────▼───────────────▼─────┐       │
│  │         Intelligence Émergente             │       │
│  │   (Hopfield + Hamiltonien + FF + ESN)      │       │
│  └────────────────────┬──────────────────────┘       │
│                       │                              │
│  ┌────────────────────▼──────────────────────┐       │
│  │             Substrate Agent               │       │
│  │  encode → H-kernel → memristor → RevNet  │       │
│  │  → ESN → ForwardForward → decode          │       │
│  └────────────────────┬──────────────────────┘       │
│                       │                              │
│  ┌────────────────────▼──────────────────────┐       │
│  │           FastAPI V2 / CLI                │       │
│  └───────────────────────────────────────────┘       │
└─────────────────────────────────────────────────────┘
```

---

## Principes Physiques

### 1. Principe de Landauer (1961)
> Effacer 1 bit = kT·ln(2) ≈ 2.87×10⁻²¹ J dissipés à 300K

Notre système **n'efface jamais** → dissipation thermique **théoriquement nulle**.

### 2. Mécanique Hamiltonienne
```
H(q, p) = T(p) + V(q) = constante

Intégrateur Störmer-Verlet (symplectique) :
  p_{n+1/2} = p_n - (dt/2)·∇V(q_n)
  q_{n+1}   = q_n + dt·∇T(p_{n+1/2})
  p_{n+1}   = p_{n+1/2} - (dt/2)·∇V(q_{n+1})
```

### 3. Réseau de Hopfield Moderne (Ramsauer 2020)
```
Énergie : E = -½·x^T·W·x
Mise à jour : x_new = X^T·softmax(β·X·x)
Capacité : exponentielle en dim (vs 0.14N pour Hopfield classique)
```

### 4. Calcul Réversible (RevNet)
```
Forward  : y1 = x1 + F(x2),  y2 = x2 + G(y1)
Inverse  : x2 = y2 - G(y1),  x1 = y1 - F(x2)
Mémoire  : O(1) (pas de stockage des activations intermédiaires)
```

### 5. Forward-Forward (Hinton 2022)
```
Bonté(x) = Σ activations²
Pass pos : maximiser Bonté sur données réelles
Pass neg : minimiser Bonté sur données contrastives
Pas de backprop global — apprentissage local par couche
```

### 6. Memristors V=IR
```
Résistance programmable → W·x en physique analogique
Énergie : < 1 pJ/op (vs ~100 pJ pour CMOS)
Mémoire = Calcul (in-memory computing)
```

---

## Structure des Fichiers

```
v2/
├── __init__.py
├── api.py                          # FastAPI production server
├── main.py                         # CLI (typer)
│
├── kernel/                         # Kernels physiques
│   ├── hamiltonian.py              # H(q,p), Störmer-Verlet
│   ├── reversible.py               # Toffoli, RevNet, gates
│   └── adiabatic_scheduler.py      # Scheduler à énergie conservée
│
├── compute/                        # Moteurs de calcul physique
│   ├── memristor.py                # Crossbar V=IR
│   ├── reservoir.py                # Echo State Network
│   ├── forward_forward.py          # Hinton 2022 FF algorithm
│   └── optical.py                  # D²NN difractif (simulé FFT)
│
├── substrate/                      # Substrat unifié
│   └── unified.py                  # CPU=RAM=DISC
│
├── models/                         # Modèles V2
│   └── continuous_transformer.py   # Linear O(n) + Hamiltonien + RevNet
│
├── agents/                         # Agents substrat-natifs
│   └── substrate_agent.py          # Pensée hamiltonienne
│
├── intelligence/                   # Couche d'intelligence émergente
│   └── physical_intelligence.py    # Hopfield + orchestration
│
└── tests/                          # Suite de tests complète
    ├── test_kernel.py
    ├── test_compute.py
    ├── test_substrate.py
    ├── test_intelligence.py
    └── test_models.py
```

---

## Installation

```bash
# Dépendances de base (numpy suffit pour le substrat)
pip install numpy loguru fastapi uvicorn pydantic typer

# Ou depuis pyproject.toml
pip install -e ".[v2]"
```

---

## Démarrage Rapide

### Serveur API
```bash
python -m v2.main serve --port 8001
# Docs : http://localhost:8001/docs
```

### Demo complète
```bash
python -m v2.main demo
```

### CLI
```bash
# Mémoriser dans le substrat
python -m v2.main learn "La physique est l'algorithme" --label physics

# Rappel associatif
python -m v2.main recall "Qu'est-ce que l'algorithme ?"

# Raisonnement hamiltonien
python -m v2.main reason "Pourquoi la physique est-elle fondamentale ?"

# Métriques
python -m v2.main stats

# Benchmark vs GPU
python -m v2.main benchmark --n-ops 1000
```

### API Python
```python
import asyncio
from v2.intelligence.physical_intelligence import EmergentIntelligence
from v2.agents.substrate_agent import SubstrateAgent

# Intelligence émergente
ei = EmergentIntelligence(dim=256)
ei.learn("La vitesse de la lumière est 299 792 458 m/s", label="speed_of_light")
label, conf = ei.recall("Quelle est la vitesse de la lumière ?")
print(f"Retrieved: '{label}' (confidence: {conf:.0%})")

result = ei.reason("Qu'est-ce que la relativité ?")
print(f"Reasoning: {result['retrieved_label']} ({result['confidence']:.0%})")

# Agent substrat
async def run():
    agent = SubstrateAgent(agent_id="my_agent", dim=256)
    result = await agent.respond("Explique le substrat unifié")
    print(result.output)

asyncio.run(run())
```

---

## Tests

```bash
# Tests V2 uniquement
pytest v2/tests/ -v

# Avec couverture
pytest v2/tests/ -v --tb=short

# Test spécifique
pytest v2/tests/test_intelligence.py::TestHopfieldSubstrate -v
```

---

## Endpoints API

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/v2/health` | Santé du système |
| `GET` | `/v2/energy` | Bilan énergétique (Landauer) |
| `GET` | `/v2/stats` | Métriques complètes |
| `GET` | `/v2/agents` | Liste des agents actifs |
| `POST` | `/v2/learn` | Mémoriser dans le substrat |
| `POST` | `/v2/recall` | Rappel associatif Hopfield |
| `POST` | `/v2/reason` | Raisonnement hamiltonien |
| `POST` | `/v2/agent/think` | Pensée hamiltonienne |
| `POST` | `/v2/agent/respond` | Réponse avec FF learning |
| `DELETE` | `/v2/agent/{id}` | Supprimer un agent |

---

## Comparaison Énergétique

| Système | Énergie par opération | Réversible | GPU requis |
|---|---|---|---|
| GPU A100 (CMOS) | ~100 pJ | Non | Oui |
| CPU classique | ~10 pJ | Non | Non |
| **Substrat V2** | **~0 (théorique)** | **Oui** | **Non** |
| Memristors réels | ~1 pJ | ~Oui | Non |
| Optique réelle | ~0.01 pJ | Oui | Non |

---

## Références Scientifiques

- **Landauer 1961** — Irreversibility and Heat Generation in the Computing Process
- **Hopfield 1982** — Neural networks and physical systems with emergent collective computational abilities, PNAS
- **Toffoli 1980** — Reversible Computing
- **Gomez et al. 2017** — The Reversible Residual Network
- **Strukov et al. 2008** — The missing memristor found, Nature
- **Jaeger 2001** — Echo State Approach to Recurrent Neural Networks
- **Katharopoulos et al. 2020** — Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention
- **Hinton 2022** — The Forward-Forward Algorithm: Some Preliminary Investigations
- **Ramsauer et al. 2020** — Hopfield Networks is All You Need
- **Lin et al. 2018** — All-optical machine learning using diffractive deep neural networks

---

## Licence

MIT — Taskforce V2, 2026
