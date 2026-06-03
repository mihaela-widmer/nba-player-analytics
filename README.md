# NBA Player Performance Analytics 🏀

A Python data analysis project exploring NBA 2023–24 player statistics using **pandas**, **numpy**, and **matplotlib**.

## What this project does

- Loads and cleans a realistic NBA player dataset
- Engineers composite performance scores using **z-score normalisation**
- Identifies top performers across multiple statistical dimensions
- Produces a **multi-panel analytics dashboard** as a publication-quality chart

## Dashboard panels

| Panel | What it shows |
|-------|--------------|
| Top 10 Composite Score | Ranked bar chart — best all-round performers |
| Points vs Assists | Scatter by position — scoring style comparison |
| FG% by Position | Box plot — efficiency distribution across roles |
| Volume vs Efficiency | Bubble chart — scoring load vs accuracy |
| League Averages | Summary table by position |

## Composite Score methodology

Weighted z-score model:

```
Score = (z_PTS × 0.35) + (z_AST × 0.25) + (z_REB × 0.25) + (z_FG% × 0.15)
```

Weights reflect the relative importance of each stat for overall player value.

## Tech stack

```
Python 3.10+
pandas 2.x       — data loading, groupby, aggregation
numpy            — z-score calculations, random seed
matplotlib       — GridSpec multi-panel figure, custom dark theme
```

## How to run

```bash
pip install pandas numpy matplotlib
python nba_analysis.py
```

Output: `nba_analytics_dashboard.png`

## Sample output

![NBA Dashboard](nba_analytics_dashboard.png)

## Skills demonstrated

- **Data wrangling** — DataFrame construction, feature engineering, groupby aggregation
- **Statistical analysis** — z-score normalisation, weighted composite metrics
- **Data visualisation** — multi-panel figures, custom dark theme, scatter/box/bar charts
- **Sports analytics** — basketball domain knowledge applied to quantitative analysis

---
*Author: Mihaela Widmer · MSc Mathematics & Computer Science*
