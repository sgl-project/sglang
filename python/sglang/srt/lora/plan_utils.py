"""Common loader for ordered LoRA plan tables."""

import pydantic


def expand_when(rows, selectors: set[str], model: type[pydantic.BaseModel]):
    """Expand disjunctive selectors in place, keeping the payload common."""
    if not isinstance(rows, list):
        return rows
    expanded = []
    for row in rows:
        if not isinstance(row, dict) or "when" not in row:
            expanded.append(row)
            continue
        name = row.get("name", "<unnamed>")
        clauses = row["when"]
        if not isinstance(clauses, list) or not clauses:
            raise ValueError(f"{name}: when must be a non-empty list")
        common = {k: v for k, v in row.items() if k != "when"}
        for i, clause in enumerate(clauses):
            try:
                if not isinstance(clause, dict) or not clause:
                    raise ValueError("expected a non-empty selector object")
                invalid = clause.keys() - selectors
                if invalid:
                    raise ValueError(f"not selector fields: {sorted(invalid)}")
                repeated = clause.keys() & common.keys()
                if repeated:
                    raise ValueError(f"duplicate selector fields: {sorted(repeated)}")
                expanded.append(model.model_validate({**common, **clause}))
            except ValueError as exc:
                raise ValueError(f"{name}.when[{i}]: {exc}") from exc
    return expanded
