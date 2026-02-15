from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def iqr_bounds(s: pd.Series) -> tuple[float, float]:
    s = s.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr
    return float(lo), float(hi)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "streaming_users.csv"
    fig_dir = project_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    print("Файл:", data_path)
    print("Размер (редове, колони):", df.shape)
    print("\nТипове на колоните:\n", df.dtypes)

    print("\n--- Липсващи стойности ---")
    na = df.isna().sum().sort_values(ascending=False)
    print(na[na > 0] if (na > 0).any() else "Няма липсващи стойности.")

    print("\n--- Дубликати ---")
    print("Брой дубликати:", df.duplicated().sum())

    print("\n--- Описателна статистика (числови) ---")
    num_df = df.select_dtypes(include=[np.number])
    print(num_df.describe().T)

    print("\n--- Разпределение по план ---")
    print(df["subscription_plan"].value_counts(dropna=False))

    # репорт за ключови променливи
    print("\n--- Outliers (IQR) ---")
    for col in ["hours_used", "num_sessions", "tenure_months", "addons_spending", "monthly_spending"]:
        if col not in df.columns:
            continue
        lo, hi = iqr_bounds(df[col])
        low_n = (df[col] < lo).sum(skipna=True)
        high_n = (df[col] > hi).sum(skipna=True)
        print(f"{col:>16}: low={int(low_n):3d}, high={int(high_n):3d}, bounds=({lo:.2f}, {hi:.2f})")
    # 1) Histogram: monthly_spending
    plt.figure()
    df["monthly_spending"].dropna().hist(bins=25)
    plt.title("Monthly spending distribution")
    plt.xlabel("monthly_spending")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(fig_dir / "hist_monthly_spending.png", dpi=150)
    plt.close()

    # 2) Boxplot: monthly_spending by plan
    plans = ["Basic", "Standard", "Premium"]
    data = [df.loc[df["subscription_plan"] == p, "monthly_spending"].dropna() for p in plans]
    plt.figure()
    plt.boxplot(data, labels=plans)
    plt.title("Monthly spending by subscription plan")
    plt.xlabel("subscription_plan")
    plt.ylabel("monthly_spending")
    plt.tight_layout()
    plt.savefig(fig_dir / "box_spending_by_plan.png", dpi=150)
    plt.close()

    # 3) Scatter: hours_used vs monthly_spending
    d = df[["hours_used", "monthly_spending"]].dropna()
    plt.figure()
    plt.scatter(d["hours_used"], d["monthly_spending"], s=12)
    plt.title("Monthly spending vs hours used")
    plt.xlabel("hours_used")
    plt.ylabel("monthly_spending")
    plt.tight_layout()
    plt.savefig(fig_dir / "scatter_hours_vs_spending.png", dpi=150)
    plt.close()

    print("\n Записани графики в:", fig_dir)
    print(" - hist_monthly_spending.png")
    print(" - box_spending_by_plan.png")
    print(" - scatter_hours_vs_spending.png")


if __name__ == "__main__":
    main()