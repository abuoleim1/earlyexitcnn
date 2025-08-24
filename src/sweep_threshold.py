# src/sweep_thresholds.py
import argparse, subprocess, re, csv, statistics as stats, sys
from src.infer import evaluate


PATTERN = re.compile(
    r"Accuracy:\s*([0-9.]+),\s*Early exits.*?:\s*([0-9.]+)%,\s*Wall time:\s*([0-9.]+)s"
)

PY = sys.executable  # use the current interpreter (works for python3 and venvs)

def run_once(t: float):
    acc, early_pct, wall = evaluate(threshold=t, quiet=True, measure="model")
    return acc, early_pct, wall

# def run_once(threshold: float) -> tuple[float, float, float]:
#     """Run infer at a given threshold; return (accuracy, early_exit_percent, wall_time_sec)."""
#     p = subprocess.run(
#         [PY, "-m", "src.infer", "--threshold", str(threshold)],
#         capture_output=True, text=True, check=True
#     )
#     out = p.stdout.strip()
#     m = PATTERN.search(out)
#     if not m:
#         raise RuntimeError(f"Could not parse infer output:\n{out}")
#     acc = float(m.group(1))
#     early = float(m.group(2))
#     wall = float(m.group(3))
#     return acc, early, wall

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="sweep_results.csv")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--thresholds", type=float, nargs="*",
                    default=[0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98])
    args = ap.parse_args()

    # Baseline: force 0% early exits
    _, _, base_time = run_once(1.10)

    rows = [("threshold","accuracy_mean","accuracy_std",
             "early_exit_pct_mean","early_exit_pct_std",
             "wall_time_sec_mean","wall_time_sec_std","speedup_vs_baseline")]

    for t in args.thresholds:
        accs, exits, times = [], [], []
        for _ in range(args.repeats):
            acc, ex, wall = run_once(t)
            accs.append(acc); exits.append(ex); times.append(wall)

        acc_m = stats.mean(accs); acc_s = (stats.pstdev(accs) if len(accs) > 1 else 0.0)
        ex_m  = stats.mean(exits); ex_s  = (stats.pstdev(exits) if len(exits) > 1 else 0.0)
        tm_m  = stats.mean(times); tm_s  = (stats.pstdev(times) if len(times) > 1 else 0.0)
        speed = base_time / tm_m if tm_m > 0 else 0.0

        print(f"τ={t:.2f}: acc={acc_m:.4f} (±{acc_s:.4f}), exits={ex_m:.2f}% (±{ex_s:.2f}), "
              f"time={tm_m:.2f}s (±{tm_s:.2f}), speedup={speed:.2f}×")

        rows.append((t, acc_m, acc_s, ex_m, ex_s, tm_m, tm_s, speed))

    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"\nWrote {args.out}")

if __name__ == "__main__":
    main()
