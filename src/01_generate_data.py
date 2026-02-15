from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_streaming_data(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # 1) Демография
    age = rng.integers(18, 70, size=n)

    # 2) Абонаментен план
    plans = np.array(["Basic", "Standard", "Premium"])
    subscription_plan = rng.choice(plans, size=n, p=[0.40, 0.35, 0.25])

    monthly_fee_map = {"Basic": 9.99, "Standard": 14.99, "Premium": 19.99}
    monthly_fee = np.array([monthly_fee_map[p] for p in subscription_plan], dtype=float)

    # 3) Използване
    # Часове: нормално около 40, но отрязваме в реалистични граници
    hours_used = rng.normal(loc=40, scale=15, size=n)
    hours_used = np.clip(hours_used, 5, 120)

    # Сесии: поасоново около 20, пак ограничено
    num_sessions = rng.poisson(lam=20, size=n)
    num_sessions = np.clip(num_sessions, 5, 60)

    # 4) Tenure (месеци като клиент)
    tenure_months = rng.integers(1, 60, size=n)

    # 5) Add-ons (експоненциално разпределение = много 0-5, малко големи)
    addons_spending = rng.exponential(scale=5, size=n)
    addons_spending = np.clip(addons_spending, 0, 30)

    # Premium потребителите по-често взимат add-ons
    addons_spending = addons_spending + np.where(subscription_plan == "Premium", 3.0, 0.0)

    # 6) Общ разход: такса + add-ons + зависимост от hours + малко шум
    noise = rng.normal(loc=0, scale=1.5, size=n)
    monthly_spending = monthly_fee + addons_spending + 0.05 * hours_used + noise
    monthly_spending = np.clip(monthly_spending, 0, None)

    df = pd.DataFrame(
        {
            "age": age,
            "subscription_plan": subscription_plan,
            "monthly_fee": monthly_fee,
            "hours_used": hours_used,
            "num_sessions": num_sessions,
            "tenure_months": tenure_months,
            "addons_spending": addons_spending,
            "monthly_spending": monthly_spending,
        }
    )

    # Малко реалистични липсващи стойности (за да има какво да чистим/проверяваме)
    # ~2% липсващи в hours_used и ~2% в num_sessions
    miss_hours_idx = rng.choice(df.index, size=max(1, int(0.02 * n)), replace=False)
    miss_sess_idx = rng.choice(df.index, size=max(1, int(0.02 * n)), replace=False)
    df.loc[miss_hours_idx, "hours_used"] = np.nan
    df.loc[miss_sess_idx, "num_sessions"] = np.nan

    return df


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    df = generate_streaming_data(n=300, seed=42)
    out_path = data_dir / "streaming_users.csv"
    df.to_csv(out_path, index=False)

    print("Dataset създаден:", out_path)
    print("Размер:", df.shape)
    print(df.head(10))


if __name__ == "__main__":
    main()