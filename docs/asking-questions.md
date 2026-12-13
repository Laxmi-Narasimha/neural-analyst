# Asking questions

Use your own column names; matching ignores case, spaces and punctuation.

## Filters

```
total sales for West in 2025
average order value where Channel = Online and Units > 5
sum Net sales where (Branch = West or Channel = Online)
```

`and` binds more tightly than `or`; use parentheses to group. Each matching row is counted once.
The answer repeats the filters it applied and how many rows matched.

## Follow-ups

```
monthly trend for Net sales for West
now only Q1 2026
what about East?
remove Branch filter
clear all filters
```

A follow-up changes the part you mention and keeps the rest. When a value or a date column is
ambiguous the chat offers choices. `cancel clarification` returns to the previous result.

## Dates and calendars

Dates are read as UTC. `last month`, `this quarter`, `last 30 days`, `Q3 2025` and `2025` all work.

**Fiscal years:** `sum Net sales in Q1 FY2026`. The chat asks which month your year starts in and
whether the label names the starting or the ending year. `FY2025-26` answers the second question by
itself. `FYTD` and `from FY2025 Q3 through FY2026 Q1` also work.

**Retail calendars:** `sum Net sales in 4-4-5 P12 FY2023`, then `what about week 53?`. The patterns
are 4-4-5, 4-5-4 and 5-4-4. The chat asks for the year-end rule and remembers it for the
conversation. `NRF` uses the published
[NRF 4-5-4 calendar](https://nrf.com/resources/4-5-4-calendar). Group with `by retail period`.

## Workbooks

The first sheet is used by default. Open **Worksheets** in the chat to pick others, or write
`sum Amount across sheets "North" and "South"`. Selected sheets are stacked by column name, and the
source sheet is available for grouping. Formulas use the values saved in the file.

## Comparing periods

```
sales in October vs September
revenue by region this month vs last month
why did sales drop in Q3 2025 compared with Q2 2025?
```

If the current period is still in progress, both periods are cut to the same number of days.

## Models

```
predict churned
predict churned, test from 2024-07-01
score this file with my churn model
```

Open the dataset you want to score before asking for scores. The answer says which saved model was
used, flags inputs that have drifted, and links to the scored rows as a download.

## Sampling

Counts, totals, medians, trends and correlations use every matching row. Some analyses, such as
clustering, work on a sample of large files; the answer then gives the sample size.
