import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Setup")
    parser.add_argument("--path", required=True, help="CSV file path (required)")
    parser.add_argument("--fieldname", required=True, help="File fieldname for analysis (required)")
    return parser.parse_args()


def analyse_t_ms() -> bool:
    args = parse_args()
    filename = args.path
    csv_path = Path.cwd() / filename
    fieldname = args.fieldname

    values: list[float] = []

    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if fieldname not in (reader.fieldnames or []):
            raise KeyError(f"Fieldname {fieldname} does not exist in {filename}")

        for row_num, row in enumerate(reader, start=2):
            raw = (row.get(fieldname) or "").strip()
            try:
                value = float(raw)
            except ValueError as err:
                raise ValueError(
                    f"Row {row_num} has invalid numeric value '{raw}' in the field '{fieldname}'"
                ) from err

            if math.isnan(value) or math.isinf(value):
                raise ValueError(
                    f"Row {row_num} has 'Nan' or 'Inf' value '{raw}' in the field '{fieldname}'"
                )
            values.append(value)

    if len(values) < 2:
        print("Not enough values")
        return True

    diffs: list[float] = []
    violations: list[str] = []

    for i in range(1, len(values)):
        previous = values[i - 1]
        current = values[i]
        diff = current - previous
        diffs.append(diff)

        if current <= previous:
            violations.append(f"rows {i + 1} -> {i + 2}: the requirement for strict t_ms increase is violated")
        elif not (9.5 <= diff <= 10.5):
            violations.append(f"rows {i + 1} -> {i + 2}: diff {diff} is not in range [9.5, 10.5] ms")

    print(
        f"File {filename}, fieldname '{fieldname}': {len(values)} values, "
        f"{len(diffs)} diffs, {len(violations)} violations"
    )
    print(f"min diff: {min(diffs)}")
    print(f"max diff: {max(diffs)}")
    print(f"mean: {statistics.mean(diffs):.3f}")

    if violations:
        print(f"Test failed: violations={violations}", file=sys.stderr)
        return False

    print("Test passed")
    return True


def main():
    ok = analyse_t_ms()
    raise SystemExit(0 if ok else 1)

if __name__ == "__main__":
    main()
