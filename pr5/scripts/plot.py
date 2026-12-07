import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def load_results(csv_path: Path):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        lines = stream.readlines()

    header = next(
        (i for i, line in enumerate(lines)
         if line.strip().startswith("name,")),
        None
    )
    if header is None:
        raise SystemExit("CSV header row 'name,...' was not found.")

    results = {}
    reader = csv.DictReader(lines[header:])

    scale_to_ms = {
        "ns": 1.0e-6,
        "us": 1.0e-3,
        "ms": 1.0,
        "s": 1.0e3,
    }

    for row in reader:
        name = (row.get("name") or "").strip()
        if not (name.startswith("BM_NoBR/") or name.startswith("BM_BR/")):
            continue

        try:
            n = int(name.split("/")[1])
            value = float(row["real_time"])
            unit = row.get("time_unit", "us").strip()
            time_ms = value * scale_to_ms[unit]
        except (ValueError, KeyError, IndexError):
            continue

        algorithm = "NoBR" if name.startswith("BM_NoBR/") else "BR"
        results.setdefault(n, {})[algorithm] = time_ms

    common = sorted(
        n for n, pair in results.items()
        if "NoBR" in pair and "BR" in pair
    )
    if not common:
        raise SystemExit("No common successful NoBR and BR benchmark sizes found.")

    return (
        common,
        [results[n]["NoBR"] for n in common],
        [results[n]["BR"] for n in common],
    )


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/results.csv")
    if not csv_path.exists():
        raise SystemExit(f"CSV file not found: {csv_path}")

    sizes, no_br, br = load_results(csv_path)
    output_dir = Path("graphs")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Combined real-complexity plot.
    plt.figure(figsize=(10, 6))
    plt.plot(sizes, no_br, marker="o", label="NoBR: shared-memory tree reduction")
    plt.plot(sizes, br, marker="s", label="BR: warp shuffle reduction")
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Vector length N (elements)")
    plt.ylabel("Execution time (ms)")
    plt.title("CUDA vector reduction: real computational complexity")
    plt.grid(True, which="both", linestyle="--", alpha=0.45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "complexity_comparison.png", dpi=180)
    plt.close()

    # Separate complexity plots for each implementation.
    for label, times in (("NoBR", no_br), ("BR", br)):
        plt.figure(figsize=(9, 5.5))
        plt.plot(sizes, times, marker="o", label=f"Measured {label}")
        plt.xscale("log", base=2)
        plt.yscale("log")
        plt.xlabel("Vector length N (elements)")
        plt.ylabel("Execution time (ms)")
        plt.title(f"Real computational complexity: {label}")
        plt.grid(True, which="both", linestyle="--", alpha=0.45)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"complexity_{label.lower()}.png", dpi=180)
        plt.close()

    # Speedup > 1 means BR is faster.
    speedup = [a / b for a, b in zip(no_br, br)]
    plt.figure(figsize=(9, 5.5))
    plt.plot(sizes, speedup, marker="o", label="T(NoBR) / T(BR)")
    plt.axhline(1.0, linestyle="--", label="Equal performance")
    plt.xscale("log", base=2)
    plt.xlabel("Vector length N (elements)")
    plt.ylabel("Speedup")
    plt.title("BR speedup relative to NoBR")
    plt.grid(True, which="both", linestyle="--", alpha=0.45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "speedup_br_vs_nobr.png", dpi=180)
    plt.close()

    print(f"Successful paired sizes: {len(sizes)}")
    print(f"Maximum tested N: {max(sizes):,}")
    print(f"Maximum BR speedup: {max(speedup):.4f}x at N={sizes[speedup.index(max(speedup))]:,}")
    print(f"Graphs saved to: {output_dir.resolve()}")
    print()
    print("N, NoBR_ms, BR_ms, Speedup")
    for n, a, b, s in zip(sizes, no_br, br, speedup):
        print(f"{n}, {a:.8f}, {b:.8f}, {s:.4f}")


if __name__ == "__main__":
    main()
