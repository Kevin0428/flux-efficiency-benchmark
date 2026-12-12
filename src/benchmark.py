import time
import os
import torch
import pandas as pd
from diffusers import Flux2KleinPipeline


def estimate_energy_wh(duration_sec: float, gpu_tdp_watts: float = 70.0) -> float:
    """
    Schätzt den Energieverbrauch in Wattstunden (Wh) anhand der Laufzeit
    und der typischen Leistungsaufnahme (TDP) der GPU (z. B. ~70W bei NVIDIA T4).
    """
    return (gpu_tdp_watts * duration_sec) / 3600.0


def run_benchmark():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Keine GPU gefunden! Bitte führe dieses Skript in Google Colab mit aktivierter GPU aus."
        )

    gpu_name = torch.cuda.get_device_name(0)
    print(f"Starte Benchmark auf GPU: {gpu_name}")

    # Kompaktes Open-Weight-Modell von Black Forest Labs (Apache 2.0 Lizenz)
    model_id = "black-forest-labs/FLUX.2-klein-4B"
    print(f"Lade Modell {model_id}...")

    pipe = Flux2KleinPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    )
    # Offloading verhindert Speicherengpässe auf der kostenlosen 16GB Colab-GPU
    pipe.enable_model_cpu_offload()

    prompt = "A sleek autonomous solar-powered robot exploring the Black Forest, photorealistic, 4k"

    # Verschiedene Konfigurationen testen (Auflösung & Steps)
    configs = [
        {"width": 512, "height": 512, "steps": 2},
        {"width": 512, "height": 512, "steps": 4},
        {"width": 768, "height": 768, "steps": 4},
        {"width": 1024, "height": 1024, "steps": 4},
    ]

    # Kurzer Warmup-Lauf, damit CUDA-Initialisierung die erste Messung nicht verfälscht
    print("Führe Warmup-Lauf durch...")
    _ = pipe(
        prompt=prompt,
        width=512,
        height=512,
        num_inference_steps=2,
        guidance_scale=1.0,
        generator=torch.Generator("cpu").manual_seed(42),
    )

    results = []

    for cfg in configs:
        w, h, steps = cfg["width"], cfg["height"], cfg["steps"]
        megapixels = round((w * h) / 1_000_000, 3)
        print(f"Teste {w}x{h} px ({megapixels} MP) mit {steps} Steps...")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        start_time = time.perf_counter()
        _ = pipe(
            prompt=prompt,
            width=w,
            height=h,
            num_inference_steps=steps,
            guidance_scale=1.0,
            generator=torch.Generator("cpu").manual_seed(42),
        )
        torch.cuda.synchronize()
        duration = time.perf_counter() - start_time

        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
        energy_wh = estimate_energy_wh(duration)

        results.append(
            {
                "gpu": gpu_name,
                "model": model_id,
                "resolution": f"{w}x{h}",
                "megapixels": megapixels,
                "steps": steps,
                "latency_sec": round(duration, 3),
                "sec_per_megapixel": round(duration / megapixels, 3),
                "peak_vram_gb": round(peak_vram_gb, 2),
                "est_energy_wh": round(energy_wh, 4),
            }
        )

    os.makedirs("results", exist_ok=True)
    output_path = "results/benchmark_results.csv"
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"\nFertig! Ergebnisse gespeichert unter: {output_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_benchmark()
