import argparse
import csv
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Union, Dict, List, Tuple

import serial

BAUD = 921600  # ESP32 Serial.begin(921600)

FIELDS_MAX_EVENT = ["max_t_ms", "red", "ir", "max_dt_us"]
FIELDS_MPU_EVENT = ["mpu_t_ms", "a_x", "a_y", "a_z", "g_x", "g_y", "g_z", "mpu_dt_us"]
INT_FIELDS = ["red", "ir", "max_dt_us", "mpu_dt_us"]

FLUSH_INTERVAL_SECONDS = 1.0


@dataclass
class Stats:
    max_accepted: int = 0
    mpu_accepted: int = 0
    errors:       int = 0


@dataclass
class SampleBuffer:
    event_type: Optional[str] = None
    values:     Dict[str, Union[int, float]] = field(default_factory=dict)

    def reset(self) -> None:
        self.event_type = None
        self.values.clear()


def validate_init_event_field_schemas():
    # Ensure MAX and MPU field lists have no duplicates and do not overlap
    # This is necessary to avoid ambiguity about what type of event the received field belongs to
    if len(FIELDS_MAX_EVENT) != len(set(FIELDS_MAX_EVENT)):
        raise ValueError(f"Duplicate field names in FIELDS_MAX_EVENT: {FIELDS_MAX_EVENT}")
    if len(FIELDS_MPU_EVENT) != len(set(FIELDS_MPU_EVENT)):
        raise ValueError(f"Duplicate field names in FIELDS_MPU_EVENT: {FIELDS_MPU_EVENT}")

    overlap = set(FIELDS_MAX_EVENT) & set(FIELDS_MPU_EVENT)
    if overlap:
        raise ValueError(f"Overlapping fields between FIELDS_MAX_EVENT and FIELDS_MPU_EVENT: {sorted(overlap)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Setup")
    parser.add_argument("--port", required=True, help="Serial port (required)")
    return parser.parse_args()


def prepare_csv(fh, fieldnames: List[str]):
    writer = csv.writer(fh)
    writer.writerow(fieldnames)
    fh.flush()
    return writer


def parse_line(raw_line: str) -> Optional[Tuple[str, str]]:
    # Parse lines like: '>a_x:%.3f\n', '>t_ms:%.3f|np\n', or '>red:%lu\n'
    line = raw_line.strip()
    if not line.startswith(">") or ":" not in line:
        return None

    key, rest = line[1:].split(":", 1) # to remove leading '>' and then split into two parts
    key = key.strip()
    value_str = rest.split("|", 1)[0].strip() # to take only the part of string that comes before '|np' in t_ms

    if not key or not value_str:
        return None

    return key, value_str


def get_event_type_for_key(key: str) -> Optional[Tuple[str, List[str]]]:
    if key in FIELDS_MAX_EVENT:
        return "MAX", FIELDS_MAX_EVENT
    if key in FIELDS_MPU_EVENT:
        return "MPU", FIELDS_MPU_EVENT
    return None


def log_error(
        fh_log,
        stats: Stats,
        log_level: str,
        message: str,
        current_values: Optional[Dict[str, Union[int, float]]] = None,
) -> None:
    """Increment error counter and write a plain-text timestamped entry to the error log.

    Parameters
    ----------
    fh_log : file_handle
        file_handle corresponding to the log file
    stats : Stats
        an object that collects statistics on processed events
    log_level : string
        logged event level (e.g. ERROR, WARNING, INFO, DEBUG)
    message : string
        message that explains the logged event in detail
    current_values : Dict (optional)
        fields of the current sample that were collected before the occurrence of the logged event
    """

    stats.errors += 1
    ts = datetime.now().isoformat(timespec="milliseconds")
    if current_values:
        line = f"[{ts}] {log_level}: {message} | current_values={current_values}\n"
    else:
        line = f"[{ts}] {log_level}: {message}\n"
    fh_log.write(line)


def convert_value(key: str, value_str: str) -> Union[int, float]:
    if key in INT_FIELDS:
        return int(value_str)
    return float(value_str)


def write_record(writer, fields: List[str], values: Dict[str, Union[int, float]]) -> None:
    row = [values[field] for field in fields]
    writer.writerow(row)


def process_event_stream(ser, writer_max, writer_mpu, fh_log, flush_targets, stats) -> None:
    """Processes the event stream from ser. Events come in two types (MAX, MPU) with different attributes.
        We construct the current event and write it to the file corresponding to the event type.
        Only completed samples are written to the file.

    Parameters
    ----------
    ser : serial.Serial
        the source of incoming events
    writer_max : CSV writer
        CSV writer that will write MAX events
    writer_mpu : CSV writer
        CSV writer that will write MPU events
    fh_log : file_handle
        file_handle corresponding to the log file
    flush_targets : List
        the list of targets to flush (e.g. [fh_log])
    stats : Stats
        an object that collects statistics on processed events
    """

    current = SampleBuffer()
    last_flush = time.monotonic()

    while True:
        raw = ser.readline()
        if not raw:
            log_error(
                fh_log,
                stats,
                "WARN",
                "Empty raw line",
                current.values,
            )
            continue

        decoded = raw.decode("utf-8", errors="replace")
        parsed = parse_line(decoded)
        if parsed is None:
            log_error(
                fh_log,
                stats,
                "WARN",
                f"Raw decoded line {decoded} parsed into None",
                current.values,
            )
            continue

        key, value_str = parsed
        event_type_and_fields = get_event_type_for_key(key)
        if event_type_and_fields is None:
            log_error(
                fh_log,
                stats,
                "WARN",
                f"Unknown event type: {key}",
                current.values,
            )
            continue

        event_type, expected_fields = event_type_and_fields

        if current.event_type is not None and current.event_type != event_type:
            log_error(
                fh_log,
                stats,
                "ERROR",
                f"Incomplete {current.event_type} sample dropped because {event_type} field '{key}' arrived",
                current.values,
            )
            current.reset()

        if current.event_type is None:
            current.event_type = event_type

        expected_idx = len(current.values)
        expected_key = expected_fields[expected_idx]

        if key != expected_key:
            log_error(
                fh_log,
                stats,
                "ERROR",
                f"Field order mismatch in {event_type}: expected '{expected_key}' but got '{key}'; sample dropped",
                current.values,
            )
            current.reset()
            continue

        try:
            current.values[key] = convert_value(key, value_str)
        except ValueError:
            log_error(
                fh_log,
                stats,
                "ERROR",
                f"Invalid numeric value '{value_str}' for {event_type} field '{key}'; sample dropped",
                current.values,
            )
            current.reset()
            continue

        if key == expected_fields[-1]: # the last field expected for this type
            if (
                    current.event_type is None
                    or len(current.values) != len(expected_fields)
                    or list(current.values.keys()) != expected_fields
            ):
                log_error(
                    fh_log,
                    stats,
                    "ERROR",
                    f"Incomplete {event_type} sample at final field {key}; sample dropped",
                    current.values,
                )
                current.reset()
                continue

            if event_type == "MAX":
                write_record(writer_max, FIELDS_MAX_EVENT, current.values)
                stats.max_accepted += 1
            else:
                write_record(writer_mpu, FIELDS_MPU_EVENT, current.values)
                stats.mpu_accepted += 1
            current.reset()

        now = time.monotonic()
        if now - last_flush >= FLUSH_INTERVAL_SECONDS:
            flush_all(flush_targets)
            last_flush = now


def flush_all(file_handles: List) -> None:
    # Flush buffered data for all open fh in file_handles
    for fh in file_handles:
        if fh is not None and not fh.closed:
            fh.flush()


def main():
    validate_init_event_field_schemas()

    args = parse_args()
    port = args.port
    stats = Stats()

    # todo Sofia: rewrite
    now = datetime.now()
    file_max = Path.cwd() / f"max_{now:%Y%m%d_%H%M%S_%f}.csv"
    file_mpu = Path.cwd() / f"mpu_{now:%Y%m%d_%H%M%S_%f}.csv"
    file_log = Path.cwd() / f"log_{now:%Y%m%d_%H%M%S_%f}.log"

    try:
        with (
            file_max.open("a", newline="", encoding="utf-8") as fh_max,
            file_mpu.open("a", newline="", encoding="utf-8") as fh_mpu,
            file_log.open("a", newline="", encoding="utf-8") as fh_log,
            serial.Serial(port, BAUD, timeout=1.0) as ser
        ):
            writer_max = prepare_csv(fh_max, FIELDS_MAX_EVENT)
            writer_mpu = prepare_csv(fh_mpu, FIELDS_MPU_EVENT)
            flush_targets = [fh_max, fh_mpu, fh_log]

            try:
                print(f"Listening on {port} at baud rate {BAUD} started at {datetime.now():%Y%m%d_%H%M%S_%f}")
                process_event_stream(ser, writer_max, writer_mpu, fh_log, flush_targets, stats)
            finally:
                print(f"Listening on {port} at baud rate {BAUD} finished at {datetime.now():%Y%m%d_%H%M%S_%f}")
                flush_all(flush_targets)
    except KeyboardInterrupt:
        print("Shutting down...")
    except serial.SerialException as exc:
        print(f"Serial error: {exc}", file=sys.stderr)
    except OSError as exc:
        print(f"I/O error: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)

    print(
        f"Stats: max_accepted = {stats.max_accepted}, ",
        f"mpu_accepted = {stats.mpu_accepted}, errors = {stats.errors}"
    )

    print(f"Files: '{file_max.name}', '{file_mpu.name}', '{file_log.name}'")


if __name__ == "__main__":
    main()
