# UK Wind Farm Digital Twin

A **Physics-Informed Neural Network (PINN)** surrogate model for fluid dynamics around UK offshore wind farms, coupled with **Multi-Agent Reinforcement Learning (MADDPG)** for turbine yaw optimisation.

## Architecture

```
Wind Conditions → PINN Surrogate → Velocity/Pressure Field → MARL Agent → Optimal Yaw Angles
       ↑                ↑                                         ↑
  UK Grid Data    Navier-Stokes                              Power + Fatigue
  (ESO / UKPN)    Regularisation                              Reward Signal
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run with synthetic demo data (no API tokens needed)
python src/pinn/train_pinn.py            # Train PINN surrogate
python src/pinn/evaluate_pinn.py         # Validate & plot results
python src/marl/train_marl.py            # Train MADDPG agents
```

## Project Structure

| Directory | Purpose |
|-----------|---------|
| `.agents/skills/` | SciML engineering patterns |
| `src/data/` | ESO/UKPN data fetchers + preprocessing |
| `src/pinn/` | Navier-Stokes PINN surrogate |
| `src/farm/` | Turbine layout & analytical wake model |
| `src/marl/` | Gymnasium env + MADDPG implementation |
| `configs/` | Hyperparameters (YAML) |
| `tests/` | pytest test suite |

## Key Concepts

- **Loss**: $L_{total} = w_d L_{data} + w_p L_{PDE}$ where $L_{PDE}$ encodes the Navier-Stokes equations
- **Farm**: Modelled after Dogger Bank (GE Haliade-X 13MW turbines)
- **RL**: MADDPG with centralised critic, decentralised actors
