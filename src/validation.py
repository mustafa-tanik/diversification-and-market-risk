"""Comparison of replicated results with the published tables and the numbers in the text."""

import pandas as pd

import config

REPORTED_FILE = config.PUBLISHED_TABLES / "reported_values.csv"


def save_table(table, name):
    folder = config.RESULTS / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{name}.csv")


def compare_tables(tables):
    """Compare replicated tables with the published versions, cell by cell."""
    rows = {}
    for name, table in tables.items():
        index_columns = list(range(table.index.nlevels))
        published = pd.read_csv(config.PUBLISHED_TABLES / f"{name}.csv", index_col=index_columns)
        numeric = table.select_dtypes("number").columns
        difference = (table[numeric] - published[numeric]).abs()
        text = table.columns.difference(numeric)
        rows[name] = {
            "numeric_cells": int(difference.count().sum()),
            "largest_difference": difference.max(axis=None),
            "text_cells_match": bool((table[text] == published[text]).all(axis=None)),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("table")


def compare_reported(statistics):
    """Compare computed statistics with the values quoted in the text of the paper.

    The tolerance is half a unit of the last reported digit unless the paper gives an
    approximation. Statements without a number are coded as one when they hold.
    """
    table = pd.read_csv(REPORTED_FILE, index_col="statistic")
    table["computed"] = statistics.astype(float).reindex(table.index)
    table["status"] = "matches"
    outside = (table["computed"] - table["reported"]).abs() > table["tolerance"] + 1e-9
    table.loc[outside, "status"] = "differs"
    table.loc[table["computed"].isna(), "status"] = "not computed"
    return table
