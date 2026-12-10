import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

def chart_city_bar(tickets: pd.DataFrame):
    """Mean resolution hours of the four metro cities as bars."""
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    metro = closed[closed["city"].isin(METRO_CITIES)]
    means = metro.groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#38bdf8")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_xlabel("City")
    ax.set_title(
        f"Hyderabad averages {means['Hyderabad']:.1f}h vs Bengaluru {means['Bengaluru']:.1f}h"
    )
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    fig.tight_layout()
    return fig

def chart_resolution_hist(tickets: pd.DataFrame):
    """Distribution of resolution_hours for closed tickets."""
    closed = tickets[tickets["resolution_hours"].notna()]["resolution_hours"].astype(float)
    median_val = closed.median()
    mean_val = closed.mean()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(closed, bins=30, color="#6366f1", edgecolor="white")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Ticket Count")
    ax.set_title(
        f"Closed tickets are right-skewed: median {median_val:.1f}h, mean {mean_val:.1f}h"
    )
    fig.tight_layout()
    return fig

def chart_corr_heatmap(features: pd.DataFrame):
    """Correlation matrix heatmap of numeric columns in subscriber_features.csv."""
    num_df = features.select_dtypes(include="number")
    corr = num_df.corr()
    churn_corr = corr["churned"].drop("churned")
    top_feat = churn_corr.abs().idxmax()
    top_val = churn_corr[top_feat]

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title(
        f"Feature correlations: {top_feat} has strongest link to churn ({top_val:+.2f})"
    )
    fig.tight_layout()
    return fig