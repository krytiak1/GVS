
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def read_benchmark_results(csv_path):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
        lines = file.readlines()

    # Находим настоящую строку заголовков CSV,
    # пропуская служебный вывод Google Benchmark.
    header_index = next(
        (i for i, line in enumerate(lines) if line.strip().startswith("name,")),
        None
    )

    if header_index is None:
        raise SystemExit("Не найдена таблица результатов в CSV.")

    reader = csv.DictReader(lines[header_index:])

    # Перевод единиц измерения в наносекунды.
    unit_to_ns = {
        "ns": 1,
        "us": 1_000,
        "ms": 1_000_000,
        "s": 1_000_000_000
    }

    data = {}

    for row in reader:
        name = row.get("name", "")

        if not name.startswith("BM_Shared/") and not name.startswith("BM_WMMA/"):
            continue

        try:
            parts = name.split("/")
            size = int(parts[1])

            value = float(row["real_time"])
            unit = row.get("time_unit", "ns").strip()

            if unit not in unit_to_ns:
                raise ValueError(f"Неизвестная единица времени: {unit}")

            time_ns = value * unit_to_ns[unit]

        except (ValueError, KeyError, IndexError):
            continue

        strategy = "Shared" if name.startswith("BM_Shared/") else "WMMA"

        data.setdefault(size, {})[strategy] = time_ns

    sizes = sorted(data)

    if not sizes:
        raise SystemExit("Не удалось прочитать результаты бенчмарков.")

    for size in sizes:
        if "Shared" not in data[size] or "WMMA" not in data[size]:
            raise SystemExit(
                f"Для размера {size} отсутствуют результаты Shared или WMMA."
            )

    return (
        sizes,
        [data[n]["Shared"] for n in sizes],
        [data[n]["WMMA"] for n in sizes]
    )


def main():
    if len(sys.argv) != 2:
        raise SystemExit(
            "Использование: python scripts/plot_results.py results.csv"
        )

    csv_path = Path(sys.argv[1])

    if not csv_path.exists():
        raise SystemExit(f"Файл не найден: {csv_path}")

    sizes, shared, wmma = read_benchmark_results(csv_path)

    speedup = [
        shared_time / wmma_time
        for shared_time, wmma_time in zip(shared, wmma)
    ]

    # График времени выполнения.
    plt.figure(figsize=(9, 6))

    plt.plot(
        sizes, shared,
        marker="o",
        linewidth=2,
        label="CUDA Shared Memory"
    )

    plt.plot(
        sizes, wmma,
        marker="s",
        linewidth=2,
        label="CUDA WMMA / Tensor Cores"
    )

    plt.xscale("log", base=2)
    plt.yscale("log")

    plt.xticks(sizes, [str(n) for n in sizes])
    plt.xlabel("Размер матрицы N × N")
    plt.ylabel("Время выполнения, нс")
    plt.title("Сравнение производительности CUDA Shared Memory и WMMA")

    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig("pr4_complexity.png", dpi=180)
    plt.close()

    # График ускорения.
    plt.figure(figsize=(9, 6))

    plt.plot(
        sizes, speedup,
        marker="o",
        linewidth=2,
        label="Shared Memory / WMMA"
    )

    plt.axhline(
        1.0,
        linestyle="--",
        linewidth=1,
        label="Одинаковая производительность"
    )

    plt.xscale("log", base=2)
    plt.xticks(sizes, [str(n) for n in sizes])

    plt.xlabel("Размер матрицы N × N")
    plt.ylabel("Ускорение")
    plt.title("Ускорение WMMA относительно Shared Memory")

    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig("pr4_speedup.png", dpi=180)
    plt.close()

    print("Графики успешно созданы:")
    print("  pr4_complexity.png")
    print("  pr4_speedup.png")
    print()
    print("Размер | Shared (ns) | WMMA (ns) | Ускорение")

    for n, s, w, sp in zip(sizes, shared, wmma, speedup):
        print(f"{n:6} | {s:11.1f} | {w:9.1f} | {sp:.3f}x")


if __name__ == "__main__":
    main()
