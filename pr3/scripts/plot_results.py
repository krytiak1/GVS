"""Build runtime-complexity and speedup plots from Google Benchmark JSON output."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json_file", nargs="?", default="results/benchmark_results.json")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    data = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
    timings = {"Naive": {}, "Shared": {}}
    for item in data.get("benchmarks", []):
        name = item.get("name", "")
        parts = name.split("/")
        if "Naive" in parts:
            strategy = "Naive"
            index = parts.index("Naive")
        elif "Shared" in parts:
            strategy = "Shared"
            index = parts.index("Shared")
        else:
            continue
        try:
            size = int(parts[index + 1])
        except (IndexError, ValueError):
            continue
        # Google Benchmark stores the numeric value together with its time_unit.
        value = item.get("real_time")
        unit = item.get("time_unit", "ns")
        to_ms = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}
        if value is not None and unit in to_ms:
            timings[strategy][size] = float(value) * to_ms[unit]

    sizes = sorted(set(timings["Naive"]) & set(timings["Shared"]))
    if not sizes:
        raise SystemExit("No matching Naive/Shared benchmark rows found in JSON.")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    plt.figure()
    for strategy in ("Naive", "Shared"):
        plt.plot(sizes, [timings[strategy][n] for n in sizes], marker="o", label=f"CUDA {strategy}")
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Размер матрицы N")
    plt.ylabel("Время выполнения, мс")
    plt.title("Реальная вычислительная сложность умножения матриц")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "complexity.png", dpi=180)
    plt.close()

    speedup = [timings["Naive"][n] / timings["Shared"][n] for n in sizes]
    plt.figure()
    plt.plot(sizes, speedup, marker="o", label="Naive / Shared")
    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.xscale("log", base=2)
    plt.xlabel("Размер матрицы N")
    plt.ylabel("Ускорение")
    plt.title("Ускорение Shared Memory относительно Naive")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "speedup.png", dpi=180)
    plt.close()

    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("N,Naive_ms,Shared_ms,Speedup\n")
        for n in sizes:
            f.write(f"{n},{timings['Naive'][n]:.9f},{timings['Shared'][n]:.9f},{timings['Naive'][n]/timings['Shared'][n]:.6f}\n")
    print(f"Created {out / 'complexity.png'}, {out / 'speedup.png'} and {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
