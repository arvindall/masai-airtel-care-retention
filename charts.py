"""Part C chart functions.

Each function must return a matplotlib Figure without saving any image file.
Tests configure matplotlib's Agg backend before importing this module.
"""

import matplotlib.pyplot as plt
import pandas as pd

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed_tickets(tickets):
    df = tickets.copy()
    df["resolution_hours"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
    return df.dropna(subset=["resolution_hours"]).copy()


def chart_city_bar(tickets):
    """Return a bar-chart Figure of mean resolution hours in four metro cities.

    Input is the clean tickets DataFrame. Plot closed-ticket mean resolution
    hours for Bengaluru, Delhi, Hyderabad, and Mumbai. The single Axes title
    must state a numerical finding, its y-axis must begin at zero, and it must
    not have a legend.

    1. Filter to rows with non-missing resolution_hours and the four metros.
    2. Convert resolution_hours to numeric before aggregation.
    3. Calculate the mean by city in a deterministic city order.
    4. Create and return a matplotlib Figure with one bar-chart Axes.
    5. Use a title containing at least one digit and set the y-axis lower bound
       to zero. Do not save the Figure.
    """
    closed = _closed_tickets(tickets)
    metro = closed[closed["city"].isin(METRO_CITIES)]
    means = metro.groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#2b5c8f")
    ax.set_ylim(bottom=0)
    ax.set_title(
        f"Mean Resolution Hours Across 4 Metro Cities (n={len(metro)} Closed Tickets)"
    )
    ax.set_xlabel("City")
    ax.set_ylabel("Mean Resolution Hours")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Return a histogram Figure for closed-ticket resolution-hour distribution.

    Input is the clean tickets DataFrame. The single Axes title must state a
    numerical finding and the histogram must contain more than five bars.

    1. Convert resolution_hours to numeric and exclude missing open tickets.
    2. Create and return a matplotlib Figure with one histogram Axes.
    3. Use more than five bins and a title containing at least one digit.
    4. Do not save the Figure.
    """
    closed = _closed_tickets(tickets)
    hours = closed["resolution_hours"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hours, bins=30, color="#4a7c59", edgecolor="white")
    ax.set_title(
        f"Closed-Ticket Resolution Distribution (n={len(hours)}, Median {hours.median():.1f}h)"
    )
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Ticket Count")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Return a heatmap Figure for the subscriber-feature correlation matrix.

    Input is the features DataFrame read from outputs/subscriber_features.csv.
    Compute correlations from numeric feature columns, return one matplotlib
    Figure, and use a title containing at least one digit.

    1. Select or coerce numeric feature columns for correlation.
    2. Create the correlation matrix.
    3. Render it on one Figure Axes as a heatmap.
    4. Use a title with at least one digit and do not save the Figure.
    """
    numeric_df = features.apply(pd.to_numeric, errors="coerce").dropna(
        axis=1,
        how="all",
    )
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    ax.set_title(
        f"Subscriber Feature Correlation Matrix ({len(corr.columns)} Numeric Features)"
    )
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig
