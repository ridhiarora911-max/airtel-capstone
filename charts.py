import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    means = tickets[tickets["city"].isin(METROS)].groupby("city")["resolution_hours"].mean()
    fig, ax = plt.subplots()
    ax.bar(means.index, means.values)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution hours")
    ax.set_title(f"{means.idxmax()} is slowest at {means.max():.1f} hours on average")
    return fig


def chart_resolution_hist(tickets):
    hours = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots()
    ax.hist(hours, bins=30)
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    ax.set_title(f"Half of closed tickets are resolved within {hours.median():.1f} hours")
    return fig


def chart_corr_heatmap(features):
    corr = features.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.colorbar(image)
    links = corr["churned"].drop(["churned", "retention_offer_declined"])
    name = links.abs().idxmax()
    ax.set_title(f"{name} has the strongest link with churn (r = {links[name]:.2f})")
    fig.tight_layout()
    return fig
