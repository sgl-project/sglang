"""Printing of the benchmark result tables: rows of a label and a value under section rules."""

from typing import Any, Iterable, Tuple

WIDTH = 50
LABEL_WIDTH = 40

# (label, value, format spec of the value, e.g. ".2f"; "" prints it as is)
Row = Tuple[str, Any, str]


def print_title(title: str) -> None:
    print("\n{s:{c}^{n}}".format(s=f" {title} ", n=WIDTH, c="="))


def print_section(title: str) -> None:
    print("{s:{c}^{n}}".format(s=title, n=WIDTH, c="-"))


def print_rows(rows: Iterable[Row]) -> None:
    for label, value, spec in rows:
        print("{:<{}} {:<10{}}".format(label, LABEL_WIDTH, value, spec))


def print_percent(label: str, percent: float) -> None:
    print("{:<{}} {:.1f}%".format(label, LABEL_WIDTH, percent))


def print_end() -> None:
    print("=" * WIDTH)
