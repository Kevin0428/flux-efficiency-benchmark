import pandas as pd
import matplotlib.pyplot as plt


def create_charts(csv_path: str = "results/benchmark_results.csv"):
    df = pd.read_csv(csv_path)

    labels = [
        f"{row['resolution']}\n({row['steps']} Step{'s' if row['steps'] > 1 else ''})"
        for _, row in df.iterrows()
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    model_name = df["model"].iloc[0]
    fig.suptitle(
        f"Diffusion Inference Efficiency Benchmark ({model_name})",
        fontsize=13,
        fontweight="bold",
    )

    # Plot 1: Inferenzzeit (Latenz)
    bars1 = ax1.bar(labels, df["latency_sec"], color="#2b5c8f", width=0.55)
    ax1.set_title("Inference Latency (Lower is Better)")
    ax1.set_ylabel("Latency (Seconds)")
    ax1.set_ylim(0, max(df["latency_sec"]) * 1.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.bar_label(bars1, fmt="%.2f s", padding=3)

    # Plot 2: Geschätzter Energieverbrauch pro Bild
    bars2 = ax2.bar(labels, df["est_energy_wh"], color="#2e8b57", width=0.55)
    ax2.set_title("Estimated Energy per Image (Wh)")
    ax2.set_ylabel("Energy (Watt-hours)")
    ax2.set_ylim(0, max(df["est_energy_wh"]) * 1.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.bar_label(bars2, fmt="%.4f Wh", padding=3)

    plt.tight_layout()
    output_img = "results/benchmark_chart.png"
    plt.savefig(output_img, dpi=300)
    print(f"Diagramm erfolgreich gespeichert unter: {output_img}")


if __name__ == "__main__":
    create_charts()