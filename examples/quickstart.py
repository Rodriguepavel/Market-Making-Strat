from glft_market_making import GLFTModel, ModelParameters
from glft_market_making.simulation import SimulationConfig, simulate

parameters = ModelParameters(sigma=0.3, A=0.9, k=0.3, gamma=0.01, Q=30, horizon=600)
model = GLFTModel(parameters)

print(model.quote(time=0.0, inventory=0, mid_price=100.0))
result = simulate(model, SimulationConfig(dt=0.25, initial_price=100.0, seed=7))
print({"pnl": result.final_pnl, "fills": result.fills})
