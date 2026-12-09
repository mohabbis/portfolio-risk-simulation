# I used OpenAI GPT-6.2 on December 8, 2026, to help draft the results visualization script.
# I verified both figures by comparing the plotted values with the official CSV and visually inspecting the generated images.

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

results_dir = Path("results")

with (results_dir / "portfolio_results.csv").open() as file:
    rows = list(csv.DictReader(file))

if len(rows) != 7 or any(
    row["validation_passed"] != "True"
    or row["run_type"] != "official"
    for row in rows
):
    raise ValueError("Expected seven validated official portfolio results.")

names = [row["portfolio"] for row in rows]
returns = [float(row["mean_return"]) * 100 for row in rows]
volatility = [float(row["volatility"]) * 100 for row in rows]
loss = [float(row["probability_of_loss"]) * 100 for row in rows]
severe_loss = [
    float(row["probability_of_loss_over_10_percent"]) * 100
    for row in rows
]

# Figure 1: Risk-return trade-off

fig, ax = plt.subplots(figsize=(10, 6))

ax.scatter(volatility, returns, s=65)

for name, x, y in zip(names, volatility, returns):
    ax.annotate(name, (x, y), xytext=(5, 7),
                textcoords="offset points", fontsize=9)

ax.set_xlabel("Annual Volatility (%)")
ax.set_ylabel("Mean Annual Return (%)")
ax.set_title("Portfolio Risk-Return Trade-off")
ax.set_xlim(-1, max(volatility) + 4)
ax.set_ylim(0, max(returns) + 1)
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(results_dir / "risk_return.png", dpi=300)
plt.close(fig)

# Figure 2: Downside risk

x = np.arange(len(names))
width = 0.36

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(x - width / 2, loss, width, label="Any loss")
bars2 = ax.bar(x + width / 2, severe_loss, width,
               label="Loss greater than 10%")

ax.bar_label(bars1, fmt="%.1f%%", fontsize=8, padding=3)
ax.bar_label(bars2, fmt="%.1f%%", fontsize=8, padding=3)

ax.set_xticks(x)
ax.set_xticklabels(names, rotation=20, ha="right")
ax.set_ylabel("Probability (%)")
ax.set_title("Downside Risk by Portfolio Allocation")
ax.set_ylim(0, max(loss) * 1.25)
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(results_dir / "loss_probability.png", dpi=300)
plt.close(fig)

print("Created results/risk_return.png")
print("Created results/loss_probability.png")
