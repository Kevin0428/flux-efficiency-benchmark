import os
import time
import platform
import psutil
import torch
import pandas as pd
from diffusers import AutoPipelineForText2Image


def get_device_info():
    """Erkennt automatisch die verfügbare Hardware (CUDA, Apple Silicon MPS oder CPU)."""
    if torch.cuda.is_available():
        return "cuda", torch.float16, torch.cuda.get_device_name(0), 70.0
    elif torch.backends.mps.is_available():
        return "mps", torch.float16, f"Apple Silicon ({platform.processor()})", 25.0
    else:
        cpu_name = platform.processor() or "Laptop CPU"
        return "cpu", torch.float32, f"CPU ({cpu_name})", 28.0


def estimate_energy_wh(duration_sec: float, tdp_watts: float) -> float:
    """Schätzt den Energieverbrauch in Wattstunden (Wh) aus Laufzeit und typischer Leistungsaufnahme."""
    return (tdp_watts * duration_sec) / 3600.0


def run_benchmark():
    device, dtype, hw_name, tdp_watts = get_device_info()
    print(f"Starte lokalen Benchmark auf: {hw_name} [Device: {device}]")

    # Kompaktes, schnelles Diffusionsmodell (~2.4 GB, ideal für lokale Tests)
    model_id = "stabilityai/sd-turbo"
    print(f"Lade Modell '{model_id}' (beim ersten Mal wird es heruntergeladen)...")

    pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype)
    pipe = pipe.to(device)

    prompt = "An autonomous solar-powered robot exploring the Black Forest, detailed, natural light"

    # Verschiedene System-Konfigurationen (Auflösung & Denoising-Steps)
    configs = [
        {"width": 384, "height": 384, "steps": 1},
        {"width": 512, "height": 512, "steps": 1},
        {"width": 512, "height": 512, "steps": 2},
        {"width": 512, "height": 512, "steps": 4},
    ]

    os.makedirs("results/samples", exist_ok=True)
    process = psutil.Process(os.getpid())

    print("Führe kurzen Warmup-Lauf durch...")
    _ = pipe(
        prompt=prompt,
        width=384,
        height=384,
        num_inference_steps=1,
        guidance_scale=0.0,
        generator=torch.Generator("cpu").manual_seed(42),
    )

    results = []

    for cfg in configs:
        w, h, steps = cfg["width"], cfg["height"], cfg["steps"]
        megapixels = round((w * h) / 1_000_000, 3)
        print(f"Teste {w}x{h} px ({megapixels} MP) mit {steps} Step(s)...")

        if device == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()
        image = pipe(
            prompt=prompt,
            width=w,
            height=h,
            num_inference_steps=steps,
            guidance_scale=0.0,  # SD-Turbo arbeitet ohne Classifier-Free Guidance
            generator=torch.Generator("cpu").manual_seed(42),
        ).images[0]

        if device == "cuda":
            torch.cuda.synchronize()

        duration = time.perf_counter() - start_time
        ram_gb = process.memory_info().rss / (1024**3)
        energy_wh = estimate_energy_wh(duration, tdp_watts)

        # Generiertes Bild speichern, um Qualität vs. Rechenzeit zu dokumentieren
        img_filename = f"results/samples/sample_{w}x{h}_steps{steps}.png"
        image.save(img_filename)

        results.append(
            {
                "hardware": hw_name,
                "device": device,
                "model": model_id,
                "resolution": f"{w}x{h}",
                "megapixels": megapixels,
                "steps": steps,
                "latency_sec": round(duration, 2),
                "sec_per_megapixel": round(duration / megapixels, 2),
                "process_ram_gb": round(ram_gb, 2),
                "est_energy_wh": round(energy_wh, 4),
            }
        )

    output_csv = "results/benchmark_results.csv"
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)

    print(f"\nBenchmark abgeschlossen! Tabelle gespeichert unter: {output_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_benchmark()