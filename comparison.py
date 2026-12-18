import matplotlib.pyplot as plt
import numpy as np


# Evaluation results
models = ["BLIP", "BLIP + Gemini"]

bleu_scores = [0.3213, 0.2725]
meteor_scores = [0.4825, 0.4612]


# Bar chart configuration
x = np.arange(len(models))
width = 0.35


# Create figure
plt.figure(figsize=(9, 6))

plt.bar(
    x - width / 2,
    bleu_scores,
    width,
    label="BLEU Score"
)

plt.bar(
    x + width / 2,
    meteor_scores,
    width,
    label="METEOR Score"
)


# Labels and title
plt.xlabel("Models")
plt.ylabel("Scores")
plt.title("BLIP vs BLIP + Gemini Performance Comparison")

plt.xticks(x, models)
plt.ylim(0, 1)

plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.5)


# Display values
for i, value in enumerate(bleu_scores):
    plt.text(i - width / 2, value + 0.01, f"{value:.4f}", ha="center")

for i, value in enumerate(meteor_scores):
    plt.text(i + width / 2, value + 0.01, f"{value:.4f}", ha="center")


# Save graph
plt.tight_layout()
plt.savefig("outputs/comparison.png", dpi=300)

plt.show()

print("Comparison graph saved successfully!")