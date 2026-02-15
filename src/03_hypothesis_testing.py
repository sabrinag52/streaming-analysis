from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


ALPHA = 0.05


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "streaming_users.csv"
    df = pd.read_csv(data_path)

    print("Hypothesis testing ===")
    print("ALPHA =", ALPHA)
    print("Файл:", data_path)
    print("Размер:", df.shape)
    df_clean = df.dropna(subset=["subscription_plan", "monthly_spending", "hours_used", "tenure_months"]).copy()
    print("Редове след dropna за ключови колони:", df_clean.shape[0])

    # ----------------------------
    # Хипотеза 1: Разлика между планове
    # ----------------------------
    print("\n--- Хипотеза 1: Разлика в monthly_spending между планове ---")
    plans = ["Basic", "Standard", "Premium"]
    groups = [df_clean.loc[df_clean["subscription_plan"] == p, "monthly_spending"].astype(float) for p in plans]

    shapiro_ps = []
    for p, g in zip(plans, groups):
        if len(g) >= 3 and len(g) <= 5000:
            sp = stats.shapiro(g).pvalue
        else:
            sp = np.nan
        shapiro_ps.append(sp)
        print(f"Shapiro p-value ({p}): {sp:.4g}")

    levene_p = stats.levene(*groups, center="median").pvalue
    print("Levene p-value (equal variances):", f"{levene_p:.4g}")

    use_anova = True
    if any((pval < ALPHA) for pval in shapiro_ps if not np.isnan(pval)):
        use_anova = False
    if levene_p < ALPHA:
        use_anova = False

    if use_anova:
        f_stat, p_val = stats.f_oneway(*groups)
        print(f"ANOVA: F={f_stat:.3g}, p={p_val:.4g}")
        test_used = "ANOVA"
    else:
        h_stat, p_val = stats.kruskal(*groups)
        print(f"Kruskal–Wallis: H={h_stat:.3g}, p={p_val:.4g}")
        test_used = "Kruskal–Wallis"

    if p_val < ALPHA:
        print(f"Извод ({test_used}): Отхвърляме H0 -> има разлика между поне два плана.")
    else:
        print(f"Извод ({test_used}): Нямаме основание да отхвърлим H0 -> няма доказана разлика.")

    if p_val < ALPHA:
        print("\nPost-hoc (Mann–Whitney, Bonferroni корекция):")
        pairs = [("Basic", "Standard"), ("Basic", "Premium"), ("Standard", "Premium")]
        m = len(pairs)
        for a, b in pairs:
            ga = df_clean.loc[df_clean["subscription_plan"] == a, "monthly_spending"]
            gb = df_clean.loc[df_clean["subscription_plan"] == b, "monthly_spending"]
            u, p_pair = stats.mannwhitneyu(ga, gb, alternative="two-sided")
            p_adj = min(p_pair * m, 1.0)
            print(f"{a:>8} vs {b:<8} raw p={p_pair:.4g} | adj p={p_adj:.4g}")

    # ----------------------------
    # Хипотеза 2: hours_used vs monthly_spending
    # ----------------------------
    print("\n--- Хипотеза 2: Връзка hours_used ~ monthly_spending ---")
    rho, p_val = stats.spearmanr(df_clean["hours_used"], df_clean["monthly_spending"])
    print(f"Spearman rho={rho:.3g}, p={p_val:.4g}")
    if p_val < ALPHA:
        print("Извод: Отхвърляме H0 -> има статистически значима монотонна връзка (очаквано положителна).")
    else:
        print("Извод: Нямаме основание да отхвърлим H0 -> няма доказана връзка.")

    # ----------------------------
    # Хипотеза 3: tenure_months vs monthly_spending
    # ----------------------------
    print("\n--- Хипотеза 3: Връзка tenure_months ~ monthly_spending ---")
    rho, p_val = stats.spearmanr(df_clean["tenure_months"], df_clean["monthly_spending"])
    print(f"Spearman rho={rho:.3g}, p={p_val:.4g}")
    if p_val < ALPHA:
        print("Извод: Отхвърляме H0 -> има статистически значима монотонна връзка.")
    else:
        print("Извод: Нямаме основание да отхвърлим H0 -> няма доказана връзка.")

    # По желание: проста линейна регресия (за интерпретация на наклон)
    print("\n(Допълнително) Линейна регресия: monthly_spending ~ tenure_months")
    lr = stats.linregress(df_clean["tenure_months"], df_clean["monthly_spending"])
    print(f"slope={lr.slope:.4g}, intercept={lr.intercept:.4g}, R^2={lr.rvalue**2:.4g}, p={lr.pvalue:.4g}")

    print("\n Край на тестовете.")


if __name__ == "__main__":
    main()