import argparse
import csv
import statistics
from pathlib import Path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Setup")
    parser.add_argument("--path", required=True, help="CSV file path (required)")
    parser.add_argument("--fieldname", required=True, help="File fieldname for analysis (required)")
    return parser.parse_args()


def analyse_dt_us():
    args = parse_args()
    filename = args.path
    csv_path = Path.cwd() / filename
    fieldname = args.fieldname

    values: list[float] = []

    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if fieldname not in (reader.fieldnames or []):
            raise KeyError(f"Fieldname {fieldname} does not exist in {filename}")

        for row in reader:
            raw = (row.get(fieldname) or "").strip()
            if not raw:
                continue
            values.append(float(raw))

    if not values:
        print("No data found")

    print(f"{len(values)} values")
    print(f"min: {min(values)}")
    print(f"max: {max(values)}")
    print(f"mean: {statistics.mean(values):.3f}")


def main():
    analyse_dt_us()


if __name__ == "__main__":
    main()
