#!/usr/bin/env python3
"""Prepare causal windows from vehicle, motor and energy storage records."""


from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
from input_aliases import normalize as normalize_header, sheet_for
import contextlib
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "CORAL-preprocessing"
VEHICLE_SHEETS = ("Vehicle", "Motor", "Energy storage")
EXCEL_COLUMN_ALIASES = {
    "Motor": {"motor_rpm": "motor_speed", "motor_torque_nm": "motor_torque"},
    "Energy storage": {"cell_voltages": "cell_volt_string",
                           "probe_temperatures": "temp_string"},
}
SCALARS = {
    "pack_voltage": ("total_voltage", "V", "Pack"),
    "pack_current": ("total_current", "A", "Pack"),
    "soc": ("SOC", "%", "Pack"),
    "speed": ("vehicle_speed", "km/h", "Vehicle"),
    "motor_speed": ("motor_speed", "rpm", "Motor"),
    "motor_torque": ("motor_torque", "N m", "Motor"),
    "temp_max": ("maximum_temperature", "degC", "Pack"),
    "temp_min": ("minimum_temperature", "degC", "Pack"),
}
CATEGORIES = {"vehicle_state": "vehicle_status", "charge_state": "charging_status", "run_mode": "operating_mode"}
SCALAR_NAMES = list(SCALARS)
CATEGORY_NAMES = list(CATEGORIES)
ARRAY_COLUMNS = {"cell": "cell_volt_string", "probe": "temp_string"}
GROUPS = ("scalar", "category", "cell", "probe")
MOTOR_FIELDS = ("motor_speed", "motor_torque")
MISSING, PARSE, SPECIAL, LENGTH, CONFLICT, OVERRIDE, RANGE = 1, 2, 4, 8, 16, 32, 64
FLAG_NAMES = {MISSING: "missing", PARSE: "parse_or_nonfinite", SPECIAL: "unverified_special_code",
              LENGTH: "array_length_mismatch", CONFLICT: "timestamp_conflict",
              OVERRIDE: "declared_invalid_field", RANGE: "verified_encoding_range"}
META_FIELDS = ["vehicle_id", "configuration_id", "pack_group", "cell_count", "probe_count",
               "units_verified", "configuration_verified", "index_mapping_verified",
               "exclude_from_tasks", "invalid_fields", "pack_voltage_dependency"]

SAMPLE_COUNTS = {"1": (104, 8), "2": (104, 13), "3": (104, 8), "4": (0, 0),
                 "5": (106, 12), "6": (0, 0), "7": (200, 64), "8": (96, 48),
                 "9": (96, 8), "10": (80, 22)}
SAMPLE_ORDER = ["2", "3", "5", "8", "9", "10"]
EP_FIELDS = ["episode_id", "vehicle_id", "configuration_id", "pack_group", "file", "sha256", "raw_offset_start", "raw_offset_end", "start_ns",
             "end_ns", "raw_rows", "grid_points", "cell_count", "probe_count", "motor_count", "motor_ids", "mode_codes",
             "longest_gap_seconds", "grid_observed_fraction", "cell_observed_fraction",
             "scalar_observed_fractions", "motor_observed_fractions", "exclude_from_tasks", "index_mapping_verified"]
WINDOW_FIELDS = ["window_id", "episode_id", "vehicle_id", "input_start_ns", "input_end_ns",
                 "label_start_ns", "label_end_ns", "context_start_ns", "context_end_ns",
                 "span_start_ns", "span_end_ns", "input_index_start", "input_index_end",
                 "input_seconds", "horizon_seconds", "original_grid_fraction", "cell_original_fraction",
                 "scalar_original_fractions", "motor_original_fractions", "A_cell", "A_system", "B_cell", "B_scalar_fields", "B_motor_fields",
                 "C_candidate", "future_cell_fraction", "future_unique_rows", "independent_window",
                 "time_block", "excluded_vehicle", "status"]
PREPARE_TABLES = [("episodes.csv", EP_FIELDS), ("windows.csv", WINDOW_FIELDS),
                  ("quality_events.csv", ["vehicle_id", "raw_row", "source_sheet", "source_row", "component_id", "reason", "detail"]),
                  ("quality_summary.csv", ["vehicle_id", "group", "reason", "element_count"])]
SKIP_FIELDS = ["vehicle_id", "path", "sha256", "error_type", "reason", "time_utc"]


class VehicleDataError(ValueError):
    pass


def groups_for(ep: dict) -> tuple:
    return GROUPS + (("motor",) if "motor_values" in ep else ())


def row_array(name: str) -> bool:
    return name.startswith("raw_") or any(name == f"{g}_{s}" for g in GROUPS + ("motor",)
                                           for s in ("values", "valid", "quality"))


def motor_column(component: str, suffix: str) -> str:
    return f"_motor_{component}_{suffix}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def dump_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def atomic_json(path: Path, data) -> None:
    temporary = path.with_name(path.name + ".tmp")
    dump_json(temporary, data)
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def safe_output(path: Path, input_dir: Path | None = None, allow_existing: bool = False) -> Path:

    out = path.expanduser().resolve()
    code = Path(__file__).resolve().parent
    if out == code or code in out.parents:
        raise ValueError("output must be outside the code directory")
    if input_dir is not None:
        inp = input_dir.resolve()
        if out == inp or inp in out.parents:
            raise ValueError("output must be outside the raw data directory")
    if not allow_existing and out.exists() and any(out.iterdir()):
        raise ValueError(f"nonempty output directory. Choose another directory. {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def default_protocol() -> dict:
    fields = {}
    for name, (column, unit, subsystem) in SCALARS.items():
        special = [65534, 65535]
        if name in {"temp_max", "temp_min"}: special = [214, 215, 254, 255, 65534, 65535]
        if name == "motor_torque": special += [65.534, 65.535]
        if name == "pack_voltage": special += [0]
        fields[name] = {"column": column, "unit_candidate": unit, "subsystem": subsystem,
                        "scale": 1.0, "offset": 0.0, "invalid_codes": [],
                        "special_code_candidates": special, "encoding_range": None,
                        "unit_verified": False, "resolution": None}
    for name, column in ARRAY_COLUMNS.items():
        fields[name] = {"column": column, "unit_candidate": "V" if name == "cell" else "degC",
                        "scale": 1.0, "offset": 0.0, "invalid_codes": [],
                        "special_code_candidates": [65.534, 65.535, 65534, 65535] if name == "cell"
                        else [214, 215, 254, 255, 65534, 65535],
                        "encoding_range": None, "unit_verified": False, "resolution": None}
    return {"version": VERSION, "status": "development_candidates_not_frozen",
            "timestamp_column": "timestamp", "fields": fields,
            "categories": {k: {"column": v, "invalid_codes": [254, 255, 65534, 65535],
                                "valid_codes": None, "encoding_verified": False}
                           for k, v in CATEGORIES.items()},
            "pending_special_policy": "flag_and_exclude_from_legal_input_and_target_preserve_raw",
            "dependency_policy": "mask_then_derive; raw_cell_extrema_and_ids_never_main_input",
            "alarm_columns": "alarm or fault fields are for auditing only",
            "derived_source_fields": ["cell_relative", "cell_spread", "probe_mean"]}


def load_protocol(path: Path | None) -> dict:
    p = default_protocol() if path is None else json.loads(path.read_text(encoding="utf-8-sig"))
    if set(p["fields"]) != set(SCALARS) | set(ARRAY_COLUMNS):
        raise ValueError("specify exactly the built-in fields and use column to map names")
    if p.get("pending_special_policy") != "flag_and_exclude_from_legal_input_and_target_preserve_raw":
        raise ValueError("unverified special codes must be recorded and masked")
    for field in p["fields"].values():
        if field["encoding_range"] is not None and not field["unit_verified"]:
            raise ValueError("range filtering requires verified units")
    return p


def truth(x) -> bool:
    return str(x).lower() in {"1", "true", "yes"}


def metadata_for(vehicle: str, supplied: dict, profile: str) -> dict:
    result = {k: "" for k in META_FIELDS}
    result.update(vehicle_id=vehicle, units_verified=False, configuration_verified=False,
                  index_mapping_verified=False, exclude_from_tasks=False, pack_voltage_dependency="unknown")
    if profile == "sample10":
        if vehicle not in SAMPLE_COUNTS: raise ValueError("sample identifiers must be between 1 and 10")
        result["cell_count"], result["probe_count"] = SAMPLE_COUNTS[vehicle]
        result["configuration_id"] = f"sample_structure_{vehicle}_unverified"
        result["exclude_from_tasks"] = vehicle == "7"
        result["invalid_fields"] = "pack_voltage" if vehicle == "8" else ""
    result.update(supplied.get(vehicle, {}))
    for k in ["units_verified", "configuration_verified", "index_mapping_verified", "exclude_from_tasks"]:
        result[k] = truth(result[k])
    for k in ["cell_count", "probe_count"]:
        result[k] = None if str(result[k]).strip() == "" else int(result[k])
        if result[k] is not None and result[k] < 0: raise ValueError("component counts cannot be negative")
    if result["pack_voltage_dependency"] not in {"unknown", "direct", "independent"}:
        raise ValueError("pack_voltage_dependency must be unknown, direct or independent")
    return result


def load_metadata(path: Path | None) -> dict:
    if path is None: return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [r["vehicle_id"] for r in rows]
    if len(set(ids)) != len(ids): raise ValueError("duplicate vehicle_id in metadata")
    return dict(zip(ids, rows))


def excel_reader():
    try:
        import openpyxl
    except ImportError as exc:
        raise ValueError('XLSX support requires openpyxl. Install it with python -m pip install openpyxl') from exc
    return openpyxl


def discover_vehicle_files(inp: Path, input_format: str) -> tuple[list[Path], list[str]]:
    extensions = {".csv", ".xlsx"} if input_format == "auto" else {"." + input_format}
    files, ignored = [], []
    for path in inp.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in extensions: continue
        if path.suffix.lower() == ".xlsx" and path.name.startswith("~$"):
            ignored.append(str(path.relative_to(inp)))
        else:
            files.append(path)
    return sorted(files, key=lambda p: str(p.relative_to(inp))), sorted(ignored)


def excel_headers(workbook, header_row: int) -> dict:
    headers = {}
    for sheet in workbook.worksheets:
        sheet.reset_dimensions()
        iterator = sheet.iter_rows(min_row=header_row, max_row=header_row, values_only=True)
        try: raw_header = next(iterator, ())
        finally: iterator.close()
        name = normalize_header(sheet.title)
        if name in headers:
            raise ValueError(f"Duplicate sheet after header normalization: {name}")
        headers[name] = [normalize_header(str(v).strip().lstrip("\ufeff")) if v is not None else "" for v in raw_header]
    return headers


def read_excel_sheet(workbook, sheet_name: str, columns: list[str], protocol: dict, args):
    if protocol["timestamp_column"] not in columns:
        raise ValueError(f"Sheet {sheet_name!r} row {args.excel_header_row} missing time column {protocol['timestamp_column']!r}")
    required = {protocol["timestamp_column"]} | {s["column"] for s in [*protocol["fields"].values(), *protocol["categories"].values()]}
    required |= {"VIN", "vin", "vehicle_identifier", "vehicle_number", "vehicle_id"}
    required |= {c for aliases in EXCEL_COLUMN_ALIASES.values() for c in aliases}
    required |= {"motor_index", "storage_index", "cell_count", "first_cell_index", "frame_cell_count", "temperature_probe_count"}
    counts = Counter(c for c in columns if c)
    duplicates = {c for c, n in counts.items() if n > 1}
    if duplicates & required:
        raise ValueError(f"Sheet {sheet_name!r} duplicate primary column names {sorted(duplicates & required)}")

    unique_columns = [f"{c}__column_{i+1}" if c in duplicates else c for i, c in enumerate(columns)]
    named = [i for i, column in enumerate(unique_columns) if column]
    names = [unique_columns[i] for i in named]
    if len(names) != len(set(names)): raise ValueError(f"Sheet {sheet_name!r} duplicate column names")
    records, raw_rows, blank_rows = [], [], 0
    for row_number, cells in enumerate(sheet_for(workbook, sheet_name).iter_rows(min_row=args.excel_header_row + 1), args.excel_header_row + 1):
        values = [cell.value for cell in cells]
        if all(v is None or isinstance(v, str) and not v.strip() for v in values):
            blank_rows += 1
            continue
        for i, cell in enumerate(cells):
            if cell.data_type == "f":
                raise ValueError(f"{sheet_name}!{cell.coordinate} contains a formula instead of an observed value")
            if (i >= len(columns) or not columns[i]) and cell.value is not None:
                raise ValueError(f"{sheet_name}!{cell.coordinate} has values without a column name")
        records.append([values[i] if i < len(values) else None for i in named])
        raw_rows.append(row_number)
    detail = {"input_format": "xlsx", "sheet_name": sheet_name, "header_row": args.excel_header_row,
              "raw_row_convention": "worksheet_row_1_based", "blank_rows_ignored": blank_rows,
              "excel_epoch": workbook.epoch.isoformat(), "excel_time_encoding": args.excel_time_encoding,
              "reader_version": excel_reader().__version__, "columns": names,
              "duplicate_nonmodel_headers": sorted(duplicates)}
    return pd.DataFrame(records, columns=names), np.asarray(raw_rows, np.int64), detail


def utc_timestamps(timestamp: pd.Series, timezone_name: str) -> pd.Series:
    if timestamp.dt.tz is None:
        timestamp = timestamp.dt.tz_localize(timezone_name, ambiguous="NaT", nonexistent="NaT")
    return timestamp.dt.tz_convert("UTC")


def declared_integer(value) -> int | None:
    try: number = float(value)
    except (TypeError, ValueError): return None
    if not math.isfinite(number) or number < 0 or number != math.floor(number) or number in {65534, 65535}:
        return None
    return int(number)


def filter_storage_frames(df: pd.DataFrame, identical: pd.Series, detail: dict, protocol: dict):

    cell_col, probe_col = [protocol["fields"][g]["column"] for g in ("cell", "probe")]
    if cell_col not in df or probe_col not in df: raise ValueError("storage field mapping mismatch")
    reasons, descriptions, references, events = {}, {}, [], []
    counters = Counter()
    records = []
    observed_ids, first_multiple_time = set(), None
    active = df.loc[(df["_source_time_ns"] != np.iinfo(np.int64).min) & ~identical]
    for timestamp, group in active.groupby("_source_time_ns", sort=True):
        rows = group.to_dict("records")


        observed_ids.update(v for row in rows if (v := declared_integer(row["storage_index"])) is not None and v > 0)
        multiple_storage = len(observed_ids) > 1
        if multiple_storage:
            if first_multiple_time is None: first_multiple_time = int(timestamp)
            counters["multiple_storage_excluded_timepoints"] += 1
        totals = {v for row in rows if (v := declared_integer(row["cell_count"])) is not None}
        probes = {v for row in rows if (v := declared_integer(row["temperature_probe_count"])) is not None}
        counts = ({"cell": 0, "probe": 0} if multiple_storage else
                  {"cell": next(iter(totals)) if len(totals) == 1 else None,
                   "probe": next(iter(probes)) if len(probes) == 1 else None})
        candidates = {"cell": [], "probe": []}
        for row in rows:
            raw_row = int(row["_source_row"])
            total = declared_integer(row["cell_count"])
            start = declared_integer(row["first_cell_index"])
            count = declared_integer(row["frame_cell_count"])
            nprobe = declared_integer(row["temperature_probe_count"])
            voltage, vflags = parse_array_with_flags(row[cell_col])
            temperature, tflags = parse_array_with_flags(row[probe_col])
            identity = declared_integer(row["storage_index"])
            cell_reason = probe_reason = ""
            if multiple_storage:
                cell_reason = "cell_multiple_storage_mapping_unverified_excluded"
                probe_reason = "probe_multiple_storage_mapping_unverified_excluded"
            elif identity is None or identity <= 0:
                cell_reason = probe_reason = "invalid_storage_identity_excluded"
            else:
                complete = (total is not None and start is not None and count is not None and count == total and
                            (start == 1 or total == 0 and start == 0))
                if counts["cell"] is None or total != counts["cell"]: cell_reason = "unverified_cell_total_excluded"
                elif not complete: cell_reason = "noncomplete_cell_frame_excluded"
                elif len(voltage) != total: cell_reason = "cell_array_length_mismatch_excluded"
                else: candidates["cell"].append((row, voltage, vflags))
                if counts["probe"] is None or nprobe != counts["probe"]: probe_reason = "unverified_probe_count_excluded"
                elif len(temperature) != nprobe: probe_reason = "probe_array_length_mismatch_excluded"
                else: candidates["probe"].append((row, temperature, tflags))
            issues = [v for v in (cell_reason, probe_reason) if v]
            if issues:
                reasons.setdefault(raw_row, []).extend(issues)
                descriptions[raw_row] = json.dumps({"cell_total": str(row["cell_count"]), "start": str(row["first_cell_index"]),
                    "frame_count": str(row["frame_cell_count"]), "cell_array_length": len(voltage), "probe_count": str(row["temperature_probe_count"]),
                    "probe_array_length": len(temperature), "observed_storage_ids": sorted(observed_ids)}, ensure_ascii=False)
        carrier = dict(rows[0])
        carrier["cell_count"] = counts["cell"]
        carrier["temperature_probe_count"] = counts["probe"]
        carrier["_storage_structure_bad"] = any(v is None for v in counts.values())
        carrier["_storage_subsystems_excluded"] = multiple_storage
        carrier["_source_conflict"] = any(group[column].nunique(dropna=False) > 1
            for spec in [*protocol["fields"].values(), *protocol["categories"].values()]
            if (column := spec["column"]) in group and column not in {cell_col, probe_col})
        for g, column in (("cell", cell_col), ("probe", probe_col)):
            available = candidates[g]
            carrier[f"_source_row_{g}"] = -1
            carrier[f"_source_conflict_{g}"] = False
            carrier[f"_storage_{g}_excluded_flag"] = 0
            if not available:
                carrier[column] = ""
                carrier[f"_storage_{g}_excluded_flag"] = OVERRIDE if multiple_storage else LENGTH
                counters[g+"_excluded_timepoints"] += 1
            else:
                first, values, flags = available[0]
                conflict = any(not np.array_equal(values, other_values, equal_nan=True) or not np.array_equal(flags, other_flags)
                               for _, other_values, other_flags in available[1:])
                carrier[column] = first[column]
                carrier[f"_source_row_{g}"] = int(first["_source_row"])
                carrier[f"_source_conflict_{g}"] = conflict
                if conflict:
                    for row, _, _ in available: reasons.setdefault(int(row["_source_row"]), []).append(g+"_timestamp_conflict")
                    counters[g+"_excluded_timepoints"] += 1
                counters[g+"_accepted_timepoints"] += int(not conflict)
        records.append(carrier)
    for i, row in enumerate(df.to_dict("records")):
        raw_row, timestamp = int(row["_source_row"]), int(row["_source_time_ns"])
        bad_time = timestamp == np.iinfo(np.int64).min
        issues = sorted(set(reasons.get(raw_row, [])))
        reason = "invalid_timestamp" if bad_time else "identical_duplicate_removed" if identical.iloc[i] else ";".join(issues) if issues else "original"
        reference = {"sheet_name": "Energy storage", "source_row": raw_row, "time_ns": None if bad_time else timestamp,
                     "reason": reason, "component_id": str(row["storage_index"]), "detail": descriptions.get(raw_row, "")}
        references.append(reference)
        if reason != "original": events.append(dict(reference))
        for item in issues: counters[item+"_rows"] += 1
    detail.update(identical_duplicates_removed=int(identical.sum()), timestamp_conflict_rows=sum(bool(set(v) & {"cell_timestamp_conflict", "probe_timestamp_conflict"}) for v in reasons.values()),
                  storage_screening=dict(counters), storage_policy="complete_frames_only;exclude_invalid_field_records;retain_vehicle_other_fields;no_auto_assembly",
                  storage_subsystem_policy="exclude_both_arrays_from_second_distinct_observed_id;retain_other_systems;no_auto_merge",
                  first_multiple_storage_time_ns=first_multiple_time)
    extra = [f"_source_{s}_{g}" for g in ("cell", "probe") for s in ("row", "conflict")]
    extra += [f"_storage_{g}_excluded_flag" for g in ("cell", "probe")] + ["_storage_structure_bad", "_storage_subsystems_excluded", "_source_conflict"]
    return pd.DataFrame(records, columns=list(dict.fromkeys(list(df)+extra))).set_index("_source_time_ns"), references, events


def read_vehicle_sheets(workbook, headers: dict, protocol: dict, args):

    tables, details, references, events = {}, [], [], []
    identities = {name: set() for name in ("VIN", "vin", "vehicle_identifier", "vehicle_number", "vehicle_id")}
    for sheet_name in VEHICLE_SHEETS:
        df, raw_rows, detail = read_excel_sheet(workbook, sheet_name, headers[sheet_name], protocol, args)
        original_columns = list(df)
        detail["input_rows"] = len(df)
        for identity, seen in identities.items():
            if identity in df: seen.update(str(v).strip() for v in df[identity].dropna() if str(v).strip())
            if len(seen) > 1: raise ValueError(f"Workbook field {identity} identifies multiple vehicles")
        motor_sheet = sheet_name == "Motor"
        component = "motor_index" if motor_sheet else "storage_index"
        if sheet_name != "Vehicle":
            if component not in df: raise ValueError(f"{sheet_name} missing {component} for component identification")
            if motor_sheet:
                raw_motor_ids = df[component].copy()
                ids = df[component].map(declared_integer)
                legal = ids.notna() & ids.gt(0)
                df["_motor_identity_invalid"] = ~legal
                detail["invalid_component_rows_excluded"] = int((~legal).sum())
                detail["motor_identity_policy"] = "exclude_unverified_id_rows_keep_other_entities_and_systems"
                df[component] = [str(int(v)) if good else None for v, good in zip(ids, legal)]
                df["_component_id"] = df[component]
            component_ids = df[component].dropna().unique().tolist() if motor_sheet else sorted({str(v)
                for raw_id in df[component] if (v := declared_integer(raw_id)) is not None and v > 0}, key=int)
            detail["component_ids"] = sorted([str(v) for v in component_ids], key=int) if motor_sheet else [str(v) for v in component_ids]
        if sheet_name == "Energy storage":
            frame_columns = ["cell_count", "first_cell_index", "frame_cell_count", "temperature_probe_count"]
            if any(c not in df for c in frame_columns): raise ValueError(f"{sheet_name} missing cell frame columns {frame_columns}")
        aliases = EXCEL_COLUMN_ALIASES.get(sheet_name, {})
        missing = set(aliases) - set(df)
        if missing: raise ValueError(f"{sheet_name} missing required columns {sorted(missing)}. Run inspect to check headers")
        if set(aliases.values()) & set(df): raise ValueError(f"{sheet_name} contains both original and mapped columns")
        timestamp = utc_timestamps(source_timestamps(df[protocol["timestamp_column"]], detail, raw_rows, args), args.timezone)
        detail["invalid_time_rows"] = int(timestamp.isna().sum())
        detail["backwards_in_source_order"] = int((timestamp.diff().dt.total_seconds() < 0).sum())
        df["_source_row"] = raw_rows
        df["_source_time_ns"] = timestamp.dt.as_unit("ns").astype("int64")
        identical = df.duplicated(subset=original_columns, keep="first") & timestamp.notna()
        if motor_sheet:
            identical &= ~df["_motor_identity_invalid"]
            motor_time_union = np.unique(df.loc[timestamp.notna(), "_source_time_ns"].to_numpy(np.int64))
        if sheet_name == "Energy storage":
            table, storage_refs, storage_events = filter_storage_frames(df.rename(columns=aliases), identical, detail, protocol)
            tables[sheet_name] = table
            references.extend(storage_refs)
            events.extend(storage_events)
            detail["column_aliases"] = aliases
            details.append(detail)
            continue
        filtered = df.loc[timestamp.notna() & ~identical].copy()
        if motor_sheet: filtered = filtered.loc[~filtered["_motor_identity_invalid"]].copy()
        keys = ["_source_time_ns", "_component_id"] if motor_sheet else ["_source_time_ns"]
        conflict = filtered.duplicated(keys, keep=False)
        conflict_keys = set(filtered.loc[conflict, keys].itertuples(index=False, name=None))
        detail["identical_duplicates_removed"] = int(identical.sum())
        detail["timestamp_conflict_rows"] = int(conflict.sum())
        time_ns = df["_source_time_ns"].to_numpy(np.int64)
        bad_times, identical_rows = timestamp.isna().to_numpy(), identical.to_numpy()
        for i in range(len(df)):
            bad = bad_times[i]
            key = (int(time_ns[i]), str(df.iloc[i]["_component_id"])) if motor_sheet else (int(time_ns[i]),)
            bad_identity = motor_sheet and bool(df.iloc[i]["_motor_identity_invalid"])
            reason = "invalid_timestamp" if bad else "invalid_motor_identity_excluded" if bad_identity else "identical_duplicate_removed" if identical_rows[i] else "timestamp_conflict" if key in conflict_keys else "original"
            reference = {"sheet_name": sheet_name, "source_row": int(raw_rows[i]),
                         "time_ns": None if bad else int(time_ns[i]), "reason": reason,
                         "component_id": str(raw_motor_ids.iloc[i]) if bad_identity else key[1] if motor_sheet else "",
                         "detail": "motor_speed;motor_torque excluded: component identity unverified" if bad_identity else ""}
            references.append(reference)
            if reason != "original": events.append(dict(reference))
        filtered["_source_conflict"] = conflict

        filtered = filtered.drop_duplicates(keys, keep="first").set_index(keys)
        tables[sheet_name] = filtered.rename(columns=aliases)
        detail["column_aliases"] = aliases
        details.append(detail)
    motor_table = tables["Motor"]
    motor_ids = sorted(motor_table.index.get_level_values("_component_id").unique().tolist(), key=int)
    motor_times = motor_time_union
    motor_wide = {}
    for component in motor_ids:
        aligned = motor_table.xs(component, level="_component_id").reindex(motor_times)
        motor_wide[motor_column(component, "seen")] = aligned["_source_row"].notna()
        for name in MOTOR_FIELDS:
            column = protocol["fields"][name]["column"]
            if protocol["fields"][name].get("sheet", "Motor") != "Motor":
                raise ValueError("motor fields must come from the Motor sheet")
            if column not in aligned:
                raise ValueError(f"motor field specification {name} specifies column {column!r} which is missing. Check the mapped headers")
            motor_wide[motor_column(component, name)] = aligned[column]
        for suffix in ("row", "conflict"):
            motor_wide[motor_column(component, suffix)] = aligned[f"_source_{suffix}"]
        for column in aligned:
            if column.startswith("_") or column == protocol["timestamp_column"]: continue
            motor_wide[f"motor[{component}]::{column}"] = aligned[column]
    tables["Motor"] = pd.DataFrame(motor_wide, index=motor_times)
    times = np.unique(np.concatenate([table.index.to_numpy(np.int64) for table in tables.values()]))
    merged = {protocol["timestamp_column"]: pd.to_datetime(times, utc=True)}
    field_sources = {}
    for name, spec in {**protocol["fields"], **protocol["categories"]}.items():
        column = spec["column"]
        if name in MOTOR_FIELDS:
            if spec.get("sheet") is None and any(column in table for sheet, table in tables.items() if sheet != "Motor"):
                raise ValueError(f"motor field {column!r} also occurs outside the Motor sheet. specify sheet in the protocol")
            field_sources[name] = {"sheet": "Motor", "column": next((k for k, v in EXCEL_COLUMN_ALIASES['Motor'].items() if v == column), column),
                                   "group": "motor", "component_ids": motor_ids}
            continue
        owners = [sheet for sheet, table in tables.items() if column in table]
        if spec.get("sheet") is not None: owners = [sheet for sheet in owners if sheet == spec["sheet"]]
        if len(owners) > 1: raise ValueError(f"primary field {column!r} in multiple sheets {owners}. specify sheet in the protocol")
        if not owners: continue
        owner = owners[0]
        table = tables[owner].reindex(times)
        merged[column] = table[column]
        row_column = f"_source_row_{name}" if f"_source_row_{name}" in table else "_source_row"
        conflict_column = f"_source_conflict_{name}" if f"_source_conflict_{name}" in table else "_source_conflict"
        merged[f"_source_row_{name}"] = table[row_column].fillna(-1).astype(np.int64)
        merged[f"_source_sheet_{name}"] = np.where(table[row_column].fillna(-1) >= 1, VEHICLE_SHEETS.index(owner), -1)
        merged[f"_source_conflict_{name}"] = table[conflict_column].eq(True)
        field_sources[name] = {"sheet": owner, "column": next((k for k, v in EXCEL_COLUMN_ALIASES.get(owner, {}).items() if v == column), column)}
    for sheet, table in tables.items():
        aligned = table.reindex(times)
        for column in table:
            if column.startswith("_source_") or column == protocol["timestamp_column"]: continue
            if column.startswith("_storage_"):
                merged[column] = aligned[column]
                continue
            if sheet == "Motor":
                merged[column] = aligned[column]
                continue
            if column not in merged: merged[f"{sheet}::{column}"] = aligned[column]
    battery = tables["Energy storage"].reindex(times)
    for group, column in [("cell", "cell_count"), ("probe", "temperature_probe_count")]:
        merged[f"_declared_{group}_count"] = pd.to_numeric(battery[column], errors="coerce")
    event_rows = {int(t): i+1 for i, t in enumerate(times)}
    for reference in references: reference["event_row"] = event_rows.get(reference["time_ns"], -1)
    for event in events:
        event["event_row"] = event_rows.get(event["time_ns"], -1)
    merged = pd.DataFrame(merged, index=times).reset_index(drop=True)
    return merged, np.arange(1, len(merged)+1, dtype=np.int64), {
        "input_format": "xlsx", "excel_layout": "vehicle-sheets", "sheet_name": None,
        "sheet_names": list(headers), "source_sheet_names": list(VEHICLE_SHEETS), "sheet_inventory": details,
        "header_row": args.excel_header_row, "raw_row_convention": "merged_event_1_based_with_field_sheet_rows",
        "blank_rows_ignored": sum(d["blank_rows_ignored"] for d in details),
        "excel_epoch": workbook.epoch.isoformat(), "excel_time_encoding": args.excel_time_encoding,
        "reader_version": excel_reader().__version__, "field_sources": field_sources, "motor_ids": motor_ids,
        "motor_policy": "separate_entities_time_and_id_key_causal_first_appearance_shared_field_scale",
        "storage_frame_policy": "complete_only_exclude_invalid_records_keep_vehicle_other_fields",
        "storage_subsystem_policy": "exclude_both_arrays_from_second_distinct_observed_id;retain_other_systems;no_auto_merge",
        "merged_event_rows": len(merged), "exact_time_union_no_raw_fill": True,
        "_source_references": references, "_source_events": events}


def read_vehicle_table(path: Path, protocol: dict, args) -> tuple[pd.DataFrame, np.ndarray, dict]:

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding=args.encoding, low_memory=False)
        df = df.rename(columns=normalize_header)
        if not df.columns.is_unique:
            raise ValueError("Duplicate columns after header normalization")
        return df, np.arange(1, len(df) + 1), {
            "input_format": "csv", "sheet_name": None, "header_row": 1,
            "raw_row_convention": "data_record_1_based", "blank_rows_ignored": 0,
            "reader_version": pd.__version__}
    openpyxl = excel_reader()
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        header_row = args.excel_header_row
        headers = excel_headers(workbook, header_row)
        if args.sheet_name is None and args.excel_layout != "single":
            if set(VEHICLE_SHEETS).issubset(headers):
                unexpected = [s for s, columns in headers.items() if s not in VEHICLE_SHEETS and protocol["timestamp_column"] in columns]
                if unexpected: raise ValueError(f"extra timestamped worksheet {unexpected} requires review")
                return read_vehicle_sheets(workbook, headers, protocol, args)
            if args.excel_layout == "vehicle-sheets": raise ValueError(f"missing worksheet {sorted(set(VEHICLE_SHEETS)-set(headers))}")
        if args.sheet_name is not None:
            if normalize_header(args.sheet_name) not in headers:
                raise ValueError(f"{path.name} missing worksheet {args.sheet_name!r}. Available sheets {list(headers)}")
            sheet_name = normalize_header(args.sheet_name)
        else:
            matches = [name for name, columns in headers.items() if protocol["timestamp_column"] in columns]
            if len(matches) != 1:
                raise ValueError(f"{path.name} with time column {protocol['timestamp_column']!r} appears in {matches} and "
                                 "Select one with --sheet-name and set --excel-header-row if needed."
                                 f"Available sheets {list(headers)}")
            sheet_name = matches[0]
        df, raw_rows, detail = read_excel_sheet(workbook, sheet_name, headers[sheet_name], protocol, args)
        detail.update(sheet_names=list(headers), excel_layout="single")
        return df, raw_rows, detail
    finally:
        workbook.close()


def inspect_workbook(args) -> None:
    path = args.input_file.expanduser().resolve()
    if not path.is_file() or path.suffix.lower() != ".xlsx": raise ValueError("inspect requires an existing XLSX file")
    digest = sha256(path)
    workbook = excel_reader().load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        headers = excel_headers(workbook, args.excel_header_row)
        report = {"path": str(path), "sha256": digest, "excel_epoch": workbook.epoch.isoformat(),
                  "header_row": args.excel_header_row, "sheet_columns": headers,
                  "known_three_sheet_names_present": set(VEHICLE_SHEETS).issubset(headers)}
    finally:
        workbook.close()
    if sha256(path) != digest: raise ValueError("workbook changed during inspection")
    out = safe_output(args.output_dir, path.parent)
    dump_json(out / "workbook_schema.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def source_timestamps(values: pd.Series, source: dict, raw_rows: np.ndarray, args) -> pd.Series:
    if source["input_format"] == "csv": return pd.to_datetime(values, errors="coerce")
    numeric = values.map(lambda v: isinstance(v, Real) and not isinstance(v, (bool, np.bool_)) and pd.notna(v))
    if numeric.any():
        if args.excel_time_encoding != "serial":
            raise ValueError(f"Sheet {source['sheet_name']!r} numeric timestamp without date format at row {raw_rows[numeric.to_numpy()][:5].tolist()} and "
                             "Use --excel-time-encoding serial only for verified Excel serial dates.")
        from openpyxl.utils.datetime import from_excel
        values = values.astype(object).copy()
        epoch = datetime.fromisoformat(source["excel_epoch"])
        for i in np.flatnonzero(numeric):
            try:
                parsed = from_excel(float(values.iloc[i]), epoch=epoch)
                values.iloc[i] = parsed if isinstance(parsed, datetime) else None
            except (ValueError, OverflowError):
                values.iloc[i] = None

    return pd.to_datetime(values, errors="coerce", format="mixed")


def parse_array_with_flags(value) -> tuple[np.ndarray, np.ndarray]:
    if value is None or pd.isna(value) or str(value).strip().lower() in {"", "nan", "null", "none"}:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.uint8)
    s = str(value).strip()
    if s.startswith("[") and s.endswith("]"): s = s[1:-1]

    tokens = re.split(r"[,;]", s)
    values, flags = [], []
    for token in tokens:
        token = token.strip()
        if token.lower() in {"", "nan", "null", "none"}:
            values.append(np.nan); flags.append(MISSING)
        else:
            try:
                number = float(token)
                values.append(number); flags.append(0 if math.isfinite(number) else PARSE)
            except ValueError:
                values.append(np.nan); flags.append(PARSE)
    return np.asarray(values, np.float32), np.asarray(flags, np.uint8)


def parse_array(value) -> np.ndarray:
    return parse_array_with_flags(value)[0]


def quality(values: np.ndarray, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    flags = np.zeros(values.shape, dtype=np.uint8)
    flags[np.isnan(values)] |= MISSING
    flags[np.isinf(values)] |= PARSE
    for code in spec.get("special_code_candidates", []):
        flags[np.isclose(values, code, rtol=0, atol=1e-5)] |= SPECIAL
    for code in spec.get("invalid_codes", []):
        flags[np.isclose(values, code, rtol=0, atol=1e-5)] |= OVERRIDE
    bounds = spec.get("encoding_range")
    if bounds is not None:
        flags[np.isfinite(values) & ((values < bounds[0]) | (values > bounds[1]))] |= RANGE
    return np.isfinite(values) & (flags == 0), flags


def causal_align(times: np.ndarray, values: np.ndarray, valid: np.ndarray, grid: np.ndarray,
                 grid_seconds: int, carry_seconds: int) -> dict:


    n, width = len(grid), values.shape[1]
    result = {"values": np.full((n, width), np.nan, np.float32),
              "visible": np.zeros((n, width), bool), "original": np.zeros((n, width), bool),
              "carried": np.zeros((n, width), bool), "age_seconds": np.full((n, width), -1, np.float32),
              "raw_index": np.full((n, width), -1, np.int32)}
    if not len(times) or not width: return result
    past = np.searchsorted(times, grid, side="right") - 1
    for j in range(width):
        last = np.maximum.accumulate(np.where(valid[:, j], np.arange(len(times)), -1))
        index = np.where(past >= 0, last[np.maximum(past, 0)], -1)
        have = index >= 0
        age = np.where(have, (grid - times[np.maximum(index, 0)]) / 1e9, -1)
        new = have & (age < grid_seconds)
        visible = have & (new | (age <= carry_seconds))
        result["values"][visible, j] = values[index[visible], j]
        result["visible"][:, j] = visible
        result["original"][:, j] = new & visible
        result["carried"][:, j] = visible & ~new
        result["age_seconds"][visible, j] = age[visible]
        result["raw_index"][visible, j] = index[visible]
    return result


def future_match(times: np.ndarray, valid_rows: np.ndarray, targets: np.ndarray,
                 cutoff: int, tolerance_seconds: int, unique: bool = True) -> np.ndarray:


    allowed = np.flatnonzero(valid_rows & (times > cutoff))
    found = np.full(len(targets), -1, dtype=np.int32)
    used = set()
    if not len(allowed): return found
    tt = times[allowed]
    tolerance = tolerance_seconds * 1_000_000_000
    for j, target in enumerate(targets):
        lo = np.searchsorted(tt, target - tolerance, side="left")
        hi = np.searchsorted(tt, target + tolerance, side="right")
        choices = [int(i) for i in allowed[lo:hi] if not unique or int(i) not in used]
        if choices:
            best = min(choices, key=lambda i: (abs(int(times[i]) - int(target)), int(times[i])))
            found[j] = best
            used.add(best)
    return found


def open_episode(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z: return {k: z[k] for k in z.files}


def slice_episode(archive: dict, row) -> dict:

    lo, hi = int(row.raw_offset_start), int(row.raw_offset_end)
    result = {k: v[lo:hi] if row_array(k) else v
              for k, v in archive.items()}
    step = int(result["grid_seconds"])*1_000_000_000
    first = ((int(result["raw_time_ns"][0])+step-1)//step)*step
    last = (int(result["raw_time_ns"][-1])//step)*step
    result["grid_time_ns"] = np.arange(first, last+1, step, dtype=np.int64)
    return result


def align_episode(ep: dict, grid: np.ndarray | None = None) -> dict:
    grid = ep["grid_time_ns"] if grid is None else grid
    aligned = {"time_ns": grid}
    for group in groups_for(ep):
        aligned[group] = causal_align(ep["raw_time_ns"], ep[f"{group}_values"], ep[f"{group}_valid"],
                                      grid, int(ep["grid_seconds"]), int(ep["carry_seconds"]))
    return aligned


def process_vehicle(path: Path, vehicle: str, meta: dict, protocol: dict, args, out: Path,
                    episode_writer, window_writer, event_writer, quality_writer) -> dict:
    try:
        digest = sha256(path)
        df, raw_rows, source_info = read_vehicle_table(path, protocol, args)
    except MemoryError:
        raise
    except Exception as exc:
        raise VehicleDataError(f"{type(exc).__name__}: {exc}") from exc
    references = source_info.pop("_source_references", None)
    source_events = source_info.pop("_source_events", [])
    if references is not None:
        rel = f"audit/{vehicle}_source_rows.csv"
        write_csv(out / rel, references, ["event_row", "sheet_name", "source_row", "time_ns", "component_id", "reason", "detail"])
        source_info.update(source_reference_file=rel, source_reference_sha256=sha256(out / rel))
    for event in source_events:
        event_writer.writerow({"vehicle_id": vehicle, "raw_row": event["event_row"],
                               "source_sheet": event["sheet_name"], "source_row": event["source_row"],
                               "component_id": event["component_id"],
                               "reason": event["reason"], "detail": event.get("detail") or str(event["time_ns"])})
    for identity in ("VIN", "vin", "vehicle_identifier", "vehicle_number", "vehicle_id"):
        if identity in df and df[identity].dropna().nunique() > 1:
            raise ValueError(f"{path.name} contains multiple vehicle identities")
    if protocol["timestamp_column"] not in df: raise ValueError(f"{path.name} missing time column")
    source_cols = [c for c in df if not c.startswith(("_source_", "_declared_", "_motor_", "_storage_"))]
    input_count = sum(s["input_rows"] for s in source_info["sheet_inventory"]) if "sheet_inventory" in source_info else len(df)
    df["_raw_row"] = raw_rows
    timestamp = source_timestamps(df[protocol["timestamp_column"]], source_info, raw_rows, args)
    timestamp = utc_timestamps(timestamp, args.timezone)
    backwards = int((timestamp.diff().dt.total_seconds() < 0).sum())
    bad_time = timestamp.isna()
    for i in np.flatnonzero(bad_time):
        event_writer.writerow({"vehicle_id": vehicle, "raw_row": int(df.iloc[i]["_raw_row"]),
                               "reason": "invalid_timestamp", "detail": str(df.iloc[i][protocol["timestamp_column"]])})
    df["_time_ns"] = timestamp.dt.as_unit("ns").astype("int64")
    df = df.loc[~bad_time].copy()
    identical = df.duplicated(subset=source_cols, keep="first")
    for _, r in df.loc[identical, ["_raw_row"]].iterrows():
        event_writer.writerow({"vehicle_id": vehicle, "raw_row": int(r["_raw_row"]),
                               "reason": "identical_duplicate_removed", "detail": "all_source_columns_equal"})
    removed_duplicates = int(identical.sum())
    df = df.loc[~identical].sort_values(["_time_ns", "_raw_row"], kind="stable").reset_index(drop=True)
    conflict = df["_time_ns"].duplicated(keep=False).to_numpy()
    for _, r in df.loc[conflict, ["_raw_row", "_time_ns"]].iterrows():
        event_writer.writerow({"vehicle_id": vehicle, "raw_row": int(r["_raw_row"]),
                               "reason": "timestamp_conflict", "detail": str(int(r["_time_ns"]))})
    n = len(df)
    if not n: raise VehicleDataError("no valid timestamps")
    times = df["_time_ns"].to_numpy(np.int64)
    values, flags, valid = {}, {}, {}
    absent_columns = []
    for group, mapping in [("scalar", SCALAR_NAMES), ("category", CATEGORY_NAMES)]:
        vals = np.full((n, len(mapping)), np.nan, np.float32)
        q = np.zeros(vals.shape, np.uint8)
        for j, name in enumerate(mapping):
            spec = protocol["fields"][name] if group == "scalar" else protocol["categories"][name]
            col = spec["column"]
            if col not in df:
                if not (name in MOTOR_FIELDS and "motor_ids" in source_info): absent_columns.append(col)
                q[:, j] |= MISSING
                continue
            numeric = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)
            if group == "scalar":
                _, q[:, j] = quality(numeric, spec)
                vals[:, j] = numeric * spec["scale"] + spec["offset"]
                if name in str(meta["invalid_fields"]).split(";"): q[:, j] |= OVERRIDE
            else:
                vals[:, j] = numeric
                q[~np.isfinite(numeric), j] |= MISSING
                q[np.isfinite(numeric) & (numeric != np.floor(numeric)), j] |= PARSE
                for code in spec["invalid_codes"]: q[numeric == code, j] |= SPECIAL
                if spec["valid_codes"] is not None:
                    if not spec["encoding_verified"]: raise ValueError("unverified category codes")
                    q[np.isfinite(numeric) & ~np.isin(numeric, spec["valid_codes"]), j] |= RANGE
            supplied_text = df[col].notna().to_numpy() & df[col].astype(str).str.strip().ne("").to_numpy()
            q[supplied_text & ~np.isfinite(numeric), j] |= PARSE
            if f"_source_conflict_{name}" in df:
                q[df[f"_source_conflict_{name}"].to_numpy(bool), j] |= CONFLICT
        q[conflict] |= CONFLICT
        values[group], flags[group], valid[group] = vals, q, np.isfinite(vals) & (q == 0)
    arrays, lengths, array_parseflags = {}, {}, {}
    for group in ARRAY_COLUMNS:
        col = protocol["fields"][group]["column"]
        if col not in df:
            absent_columns.append(col)
            arrays[group] = [np.empty(0, np.float32) for _ in range(n)]
            array_parseflags[group] = [np.empty(0, np.uint8) for _ in range(n)]
        else:
            parsed = [parse_array_with_flags(x) for x in df[col]]
            arrays[group] = [x[0] for x in parsed]
            array_parseflags[group] = [x[1] for x in parsed]
        lengths[group] = np.array([len(x) for x in arrays[group]], np.int32)

    counts = [meta["cell_count"], meta["probe_count"]]
    motor_ids = source_info.get("motor_ids", [])
    known_motors = set()
    if "motor_ids" in source_info:
        motor_seen = np.column_stack([df[motor_column(c, "seen")].eq(True).to_numpy() for c in motor_ids]) if motor_ids else np.zeros((n, 0), bool)
    shapes, boundary, bad_length = [], np.zeros(n, bool), np.zeros(n, bool)
    previous_mode, previous_bad, previous_shape = None, False, None
    state = [None] * len(CATEGORY_NAMES)
    for i in range(n):
        mismatch = "_storage_structure_bad" in df and df.iloc[i]["_storage_structure_bad"] == True
        for j, group in enumerate(("cell", "probe")):
            if "_storage_subsystems_excluded" in df and df.iloc[i]["_storage_subsystems_excluded"] == True:
                counts[j] = 0
                continue
            length = int(lengths[group][i])
            declared_column = f"_declared_{group}_count"
            if declared_column in df and pd.notna(df.iloc[i][declared_column]):
                declared = int(df.iloc[i][declared_column])
                if meta[f"{group}_count"] is None: counts[j] = declared
                elif declared != meta[f"{group}_count"]: mismatch = True
            if counts[j] is None:
                if length: counts[j] = length
            elif declared_column not in df and meta[f"{group}_count"] is None and length and length != counts[j]:
                counts[j] = length
            elif length and length != counts[j]: mismatch = True
        if "motor_ids" in source_info:
            known_motors.update(c for j, c in enumerate(motor_ids) if motor_seen[i, j])
        current_motors = tuple(sorted(known_motors, key=int))
        shape = tuple(c or 0 for c in counts) + (current_motors,)
        for j in range(len(state)):
            if valid["category"][i, j]: state[j] = int(values["category"][i, j])
        mode = tuple(state)
        gap = i > 0 and int(times[i] - times[i-1]) > args.episode_gap_seconds * 1e9
        boundary[i] = i == 0 or gap or shape != previous_shape or mode != previous_mode or mismatch or previous_bad
        shapes.append(shape)
        bad_length[i] = mismatch
        previous_shape, previous_mode, previous_bad = shape, mode, mismatch
    for i in np.flatnonzero(bad_length):
        event_writer.writerow({"vehicle_id": vehicle, "raw_row": int(df.iloc[i]["_raw_row"]),
                               "reason": "declared_array_count_mismatch", "detail": f"cell={lengths['cell'][i]},probe={lengths['probe'][i]}"})
    audit_cols = [c for c in source_cols if "alarm" in c or "fault" in c]
    if audit_cols:
        df[["_raw_row", "_time_ns"] + audit_cols].to_csv(out / "audit" / f"{vehicle}.csv", index=False, encoding="utf-8-sig")
    starts = np.flatnonzero(boundary)
    ends = np.r_[starts[1:], n]
    quality_counts = Counter()
    ep_count = win_count = 0
    shards, episode_rows = {}, []
    pools = Counter()
    for segment, (start, end) in enumerate(zip(starts, ends)):
        count_cell, count_probe, segment_motors = shapes[start]
        ep = {"raw_time_ns": times[start:end], "raw_row": df["_raw_row"].to_numpy(np.int64)[start:end],
              "grid_seconds": np.array(args.grid_seconds), "carry_seconds": np.array(args.carry_seconds),
              "pack_voltage_dependency": np.array(meta["pack_voltage_dependency"])}
        for group, names in [("scalar", SCALAR_NAMES), ("category", CATEGORY_NAMES), ("cell", ["cell"]), ("probe", ["probe"])]:
            for kind in ("row", "sheet"):
                parts = []
                for name in names:
                    column = f"_source_{kind}_{name}"
                    spec = protocol["categories"][name] if group == "category" else protocol["fields"][name]
                    if column in df: part = df[column].to_numpy(np.int64)[start:end]
                    elif spec["column"] not in df: part = np.full(end-start, -1, np.int64)
                    else: part = ep["raw_row"] if kind == "row" else np.zeros(end-start, np.int64)
                    parts.append(part)
                ep[f"raw_{group}_source_{kind}"] = np.column_stack(parts) if group in {"scalar", "category"} else parts[0]
        for group in ("scalar", "category"):
            for suffix, source in [("values", values), ("valid", valid), ("quality", flags)]:
                ep[f"{group}_{suffix}"] = source[group][start:end]
        if "motor_ids" in source_info:
            width = len(segment_motors)*len(MOTOR_FIELDS)
            a = np.full((end-start, width), np.nan, np.float32)
            q = np.full(a.shape, MISSING, np.uint8)
            source_rows = np.full(a.shape, -1, np.int64)
            for m, component in enumerate(segment_motors):
                rows = df[motor_column(component, "row")].iloc[start:end].fillna(-1).to_numpy(np.int64)
                conflicted = df[motor_column(component, "conflict")].iloc[start:end].eq(True).to_numpy()
                for f, name in enumerate(MOTOR_FIELDS):
                    j = m*len(MOTOR_FIELDS)+f
                    spec = protocol["fields"][name]
                    column = df[motor_column(component, name)].iloc[start:end]
                    numeric = pd.to_numeric(column, errors="coerce").to_numpy(np.float32)
                    _, q[:, j] = quality(numeric, spec)
                    text = column.notna().to_numpy() & column.astype(str).str.strip().ne("").to_numpy()
                    q[text & ~np.isfinite(numeric), j] |= PARSE
                    q[conflicted | conflict[start:end], j] |= CONFLICT
                    if name in str(meta["invalid_fields"]).split(";"): q[:, j] |= OVERRIDE
                    a[:, j] = numeric*spec["scale"]+spec["offset"]
                    source_rows[:, j] = rows
            ep.update(motor_values=a, motor_quality=q, motor_valid=np.isfinite(a) & (q == 0),
                      motor_ids=np.asarray(segment_motors, dtype=str), motor_fields=np.asarray(MOTOR_FIELDS),
                      raw_motor_source_row=source_rows,
                      raw_motor_source_sheet=np.where(source_rows >= 1, VEHICLE_SHEETS.index("Motor"), -1))
        for group, count in [("cell", count_cell), ("probe", count_probe)]:
            a = np.full((end-start, count), np.nan, np.float32)
            q = np.full(a.shape, MISSING, np.uint8)
            for local, i in enumerate(range(start, end)):
                original = arrays[group][i]
                if len(original) == count and count:
                    _, q[local] = quality(original, protocol["fields"][group])
                    q[local] |= array_parseflags[group][i]
                    a[local] = original * protocol["fields"][group]["scale"] + protocol["fields"][group]["offset"]
                elif len(original): q[local] |= LENGTH
            q[conflict[start:end]] |= CONFLICT
            if f"_source_conflict_{group}" in df:
                q[df[f"_source_conflict_{group}"].to_numpy(bool)[start:end]] |= CONFLICT
            if f"_storage_{group}_excluded_flag" in df:
                excluded = df[f"_storage_{group}_excluded_flag"].iloc[start:end].to_numpy(dtype=np.uint8, na_value=0)
                q |= excluded[:, None]
            ep[f"{group}_values"], ep[f"{group}_quality"] = a, q
            ep[f"{group}_valid"] = np.isfinite(a) & (q == 0)
        for group in groups_for(ep):
            quality_flags = ep[f"{group}_quality"]
            if group == "scalar" and "motor_values" in ep:
                quality_flags = quality_flags[:, [j for j, name in enumerate(SCALAR_NAMES) if name not in MOTOR_FIELDS]]
            for bit, name in FLAG_NAMES.items():
                quality_counts[(group, name)] += int(((quality_flags & bit) != 0).sum())
        step = args.grid_seconds * 1_000_000_000
        first = ((int(times[start]) + step - 1) // step) * step

        last = (int(times[end-1]) // step) * step
        ep["grid_time_ns"] = np.arange(first, last + 1, step, dtype=np.int64)
        eid = f"{vehicle}_e{segment:06d}"

        key = (count_cell, count_probe, segment_motors)
        motor_suffix = "_motors_" + ("_".join(segment_motors) or "none") if "motor_ids" in source_info else ""
        rel = f"episodes/{vehicle}/structure_{count_cell}_{count_probe}{motor_suffix}.npz"
        if key not in shards:
            shards[key] = {"parts": {k: [] for k in ep if row_array(k)}, "rows": 0, "file": rel}
        shard = shards[key]
        offset_start, offset_end = shard["rows"], shard["rows"]+end-start
        for name in shard["parts"]: shard["parts"][name].append(ep[name])
        shard["rows"] = offset_end
        aligned = align_episode(ep)
        row_seen = np.zeros(len(ep["grid_time_ns"]), bool)
        for group in groups_for(ep): row_seen |= aligned[group]["original"].any(axis=1)
        scalar_fr = {name: float(aligned["scalar"]["original"][:, j].mean()) if len(row_seen) else 0.0
                     for j, name in enumerate(SCALAR_NAMES)}
        cell_fr = float(aligned["cell"]["original"].mean()) if count_cell and len(row_seen) else 0.0
        motor_fr = {f"motor[{c}].{name}": float(aligned["motor"]["original"][:, j].mean()) if len(row_seen) else 0.0
                    for j, (c, name) in enumerate((c, name) for c in segment_motors for name in MOTOR_FIELDS)}
        ep_row = {"episode_id": eid, "vehicle_id": vehicle,
                  "configuration_id": meta["configuration_id"] or f"inferred_{count_cell}_{count_probe}_unverified",
                  "pack_group": meta["pack_group"], "file": rel, "sha256": "", "raw_offset_start": offset_start,
                  "raw_offset_end": offset_end, "start_ns": int(times[start]),
                  "end_ns": int(times[end-1]), "raw_rows": int(end-start), "grid_points": len(row_seen),
                  "cell_count": count_cell, "probe_count": count_probe, "motor_count": len(segment_motors),
                  "motor_ids": json.dumps(segment_motors), "motor_observed_fractions": json.dumps(motor_fr),
                  "mode_codes": json.dumps(values["category"][start].tolist()),
                  "longest_gap_seconds": float(np.diff(times[start:end]).max()/1e9) if end-start > 1 else 0,
                  "grid_observed_fraction": float(row_seen.mean()) if len(row_seen) else 0,
                  "cell_observed_fraction": cell_fr, "scalar_observed_fractions": json.dumps(scalar_fr),
                  "exclude_from_tasks": meta["exclude_from_tasks"], "index_mapping_verified": meta["index_mapping_verified"]}
        episode_rows.append(ep_row)
        for window in make_windows(ep, aligned, eid, vehicle, meta, args):
            window_writer.writerow(window)
            win_count += 1
            for pool in ("A_cell", "A_system", "B_cell", "C_candidate"):
                pools[pool] += int(window[pool])
            pools["B_scalar"] += int(bool(window["B_scalar_fields"]))
            pools["B_motor"] += int(bool(window["B_motor_fields"]))
        ep_count += 1
    folder = out / "episodes" / vehicle
    folder.mkdir(exist_ok=True)
    hashes = {}
    for (ncell, nprobe, segment_motors), shard in shards.items():
        rel = shard["file"]
        archive = {k: np.concatenate(parts, axis=0) for k, parts in shard["parts"].items()}
        archive.update(grid_seconds=np.array(args.grid_seconds), carry_seconds=np.array(args.carry_seconds),
                       pack_voltage_dependency=np.array(meta["pack_voltage_dependency"]),
                       source_sheet_names=np.asarray(source_info.get("source_sheet_names", [source_info.get("sheet_name") or ""])))
        if "motor_ids" in source_info:
            archive.update(motor_ids=np.asarray(segment_motors, dtype=str), motor_fields=np.asarray(MOTOR_FIELDS))
        np.savez_compressed(out / rel, **archive)
        hashes[rel] = sha256(out / rel)
        del archive
    for row in episode_rows:
        row["sha256"] = hashes[row["file"]]
        episode_writer.writerow(row)
    for (group, reason), count in sorted(quality_counts.items()):
        quality_writer.writerow({"vehicle_id": vehicle, "group": group, "reason": reason, "element_count": count})
    if sha256(path) != digest: raise ValueError(f"input changed during processing {path.name}")
    return {"vehicle_id": vehicle, "path": str(path.resolve()), "sha256": digest, **source_info,
            "input_rows": input_count, "invalid_time_rows": int(bad_time.sum()) + sum(s["invalid_time_rows"] for s in source_info.get("sheet_inventory", [])),
            "identical_duplicates_removed": removed_duplicates + sum(s["identical_duplicates_removed"] for s in source_info.get("sheet_inventory", [])),
            "timestamp_conflict_rows": int(conflict.sum()) + sum(s["timestamp_conflict_rows"] for s in source_info.get("sheet_inventory", [])),
            "parsed_rows": n, "backwards_in_source_order": sum(s["backwards_in_source_order"] for s in source_info["sheet_inventory"]) if "sheet_inventory" in source_info else backwards,
            "array_mismatch_rows": int(bad_length.sum()),
            "cell_length_counts": dict(Counter(map(int, lengths["cell"]))),
            "probe_length_counts": dict(Counter(map(int, lengths["probe"]))),
            "absent_columns": absent_columns, "episodes": ep_count, "archives": len(shards), "windows": win_count,
            "task_candidate_windows": dict(pools)}


def make_windows(ep: dict, aligned: dict, eid: str, vehicle: str, meta: dict, args):
    grid, raw = ep["grid_time_ns"], ep["raw_time_ns"]
    cell_valid, scalar_valid = ep["cell_valid"], ep["scalar_valid"]
    nc = cell_valid.shape[1]
    seen = np.zeros(len(grid), bool)
    for group in groups_for(ep): seen |= aligned[group]["original"].any(axis=1)
    seen_cumsum = np.r_[0, np.cumsum(seen)]
    sc_cumsum = np.vstack([np.zeros((1, len(SCALAR_NAMES))), np.cumsum(aligned["scalar"]["original"], axis=0)])
    cell_cumsum = np.r_[0, np.cumsum(aligned["cell"]["original"].sum(axis=1))]
    motor_names = [f"motor[{c}].{name}" for c in ep.get("motor_ids", []) for name in MOTOR_FIELDS]
    motor_cumsum = np.vstack([np.zeros((1, len(motor_names))), np.cumsum(aligned["motor"]["original"], axis=0)]) if "motor" in aligned else np.zeros((len(grid)+1, 0))
    valid_cell_rows = cell_valid.mean(axis=1) >= args.min_cell_fraction if nc else np.zeros(len(raw), bool)
    for history in args.input_seconds:
        for horizon in args.horizons:
            previous_end = -1
            points = history // args.grid_seconds + 1
            for end in range(points-1, len(grid), args.stride_seconds // args.grid_seconds):
                cutoff = int(grid[end])
                nominal_end = cutoff + (horizon + args.future_tolerance_seconds) * 1_000_000_000
                if nominal_end > int(raw[-1]): continue
                start = end - points + 1
                row_fraction = float((seen_cumsum[end+1]-seen_cumsum[start])/points)
                cell_fraction = float((cell_cumsum[end+1]-cell_cumsum[start])/(points*nc)) if nc else 0
                scalar_fraction = (sc_cumsum[end+1]-sc_cumsum[start])/points
                motor_fraction = (motor_cumsum[end+1]-motor_cumsum[start])/points
                past_indices = []
                for group in groups_for(ep):
                    indices = aligned[group]["raw_index"][start:end+1]
                    if np.any(indices >= 0): past_indices.append(int(indices[indices >= 0].min()))
                span_start = min(int(grid[start]), int(raw[min(past_indices)])) if past_indices else int(grid[start])
                future_at = np.array([cutoff + horizon*1_000_000_000], np.int64)
                future_sc = [future_match(raw, scalar_valid[:, j], future_at, cutoff,
                                         args.future_tolerance_seconds)[0] >= 0 for j in range(len(SCALAR_NAMES))]
                future_cell = future_match(raw, valid_cell_rows, future_at, cutoff,
                                           args.future_tolerance_seconds)[0] >= 0 if nc else False
                targets = np.arange(cutoff + args.grid_seconds*1_000_000_000,
                                    cutoff + (horizon+args.grid_seconds)*1_000_000_000,
                                    args.grid_seconds*1_000_000_000, dtype=np.int64)
                matched = future_match(raw, valid_cell_rows, targets, cutoff, args.future_tolerance_seconds) if nc else np.full(len(targets), -1)
                future_fraction = float((matched >= 0).mean()) if len(targets) else 0
                excluded = bool(meta["exclude_from_tasks"])
                dense = row_fraction >= args.min_observed_fraction and not excluded
                cell_dense = dense and nc > 0 and cell_fraction >= args.min_observed_fraction
                A_cell = cell_dense and bool(aligned["cell"]["original"][end].any())
                A_system = dense and bool(np.any((scalar_fraction >= args.min_observed_fraction) & aligned["scalar"]["original"][end]))
                b_fields = [SCALAR_NAMES[j] for j in range(len(SCALAR_NAMES)) if dense and
                            scalar_fraction[j] >= args.min_observed_fraction and future_sc[j]]
                b_motor = [name for j, name in enumerate(motor_names) if dense and
                           motor_fraction[j] >= args.min_observed_fraction and
                           future_match(raw, ep["motor_valid"][:, j], future_at, cutoff, args.future_tolerance_seconds)[0] >= 0]
                if motor_names:
                    A_system |= dense and bool(np.any((motor_fraction >= args.min_observed_fraction) & aligned["motor"]["original"][end]))
                c_ok = cell_dense and future_fraction >= args.min_future_fraction
                independent = span_start > previous_end
                if independent: previous_end = nominal_end
                wid = f"{eid}_L{history}_H{horizon}_g{end}"
                yield {"window_id": wid, "episode_id": eid, "vehicle_id": vehicle,
                       "input_start_ns": int(grid[start]), "input_end_ns": cutoff,
                       "label_start_ns": cutoff+1, "label_end_ns": nominal_end,
                       "context_start_ns": "", "context_end_ns": "",
                       "span_start_ns": span_start, "span_end_ns": nominal_end,
                       "input_index_start": start, "input_index_end": end,
                       "input_seconds": history, "horizon_seconds": horizon,
                       "original_grid_fraction": row_fraction, "cell_original_fraction": cell_fraction,
                       "scalar_original_fractions": json.dumps(dict(zip(SCALAR_NAMES, scalar_fraction.tolist()))),
                       "motor_original_fractions": json.dumps(dict(zip(motor_names, motor_fraction.tolist()))),
                       "A_cell": A_cell, "A_system": A_system, "B_cell": cell_dense and future_cell,
                       "B_scalar_fields": ";".join(b_fields), "B_motor_fields": ";".join(b_motor), "C_candidate": c_ok,
                       "future_cell_fraction": future_fraction, "future_unique_rows": int((matched >= 0).sum()),
                       "independent_window": independent, "time_block": cutoff // (3600*1_000_000_000),
                       "excluded_vehicle": excluded, "status": "C_pending_source_resolution_and_degeneracy_check"}


@contextlib.contextmanager
def prepare_lock(out: Path):

    with (out / ".prepare.lock").open("a+b") as handle:
        if handle.tell() == 0: handle.write(b"0"); handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("preprocessing already running for this output") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def checkpoint_vehicle(path: Path, vehicle: str, meta: dict, protocol: dict, args, out: Path) -> dict:
    checkpoint = out / "checkpoints" / vehicle
    status_path = checkpoint / "status.json"
    if status_path.exists():
        saved = json.loads(status_path.read_text(encoding="utf-8-sig"))
        if saved.get("status") not in {"complete", "skipped"}: raise ValueError(f"{vehicle} invalid checkpoint state")
        try: digest = sha256(path)
        except OSError: digest = None
        if saved["input_sha256"] != digest: raise ValueError(f"{vehicle} source file differs from checkpoint. Use a new output directory")
        if saved["status"] == "complete" and (saved["record"]["sha256"] != digest or saved["record"]["vehicle_id"] != vehicle):
            raise ValueError(f"{vehicle} checkpoint manifest mismatch")
        for rel, expected in saved.get("artifacts", {}).items():
            candidate = (out / rel).resolve()
            if out not in candidate.parents or not candidate.is_file() or sha256(candidate) != expected:
                raise ValueError(f"{vehicle} checkpoint artifact verification failed {rel}")
        print(f"Verified checkpoint {vehicle}({saved['status']}), reusing results", flush=True)
        return saved

    orphan_paths = [out / "episodes" / vehicle, out / "audit" / f"{vehicle}.csv",
                    out / "audit" / f"{vehicle}_source_rows.csv", checkpoint]
    if any(p.exists() for p in orphan_paths):
        interrupted = out / ".interrupted"; interrupted.mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix=vehicle + "_", dir=interrupted))
        for p in orphan_paths:
            if p.exists():
                dest = backup / p.relative_to(out)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(dest))
    with tempfile.TemporaryDirectory(prefix="vehicle_", dir=out / ".work") as tmp:
        stage = Path(tmp)
        (stage / "episodes").mkdir(); (stage / "audit").mkdir()
        with contextlib.ExitStack() as stack:
            writers = []
            for filename, fields in PREPARE_TABLES:
                handle = stack.enter_context((stage / filename).open("w", newline="", encoding="utf-8-sig"))
                writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writers.append(writer)
            try:
                record = process_vehicle(path, vehicle, meta, protocol, args, stage, *writers)
            except (MemoryError, OSError):
                raise
            except Exception as exc:
                try: digest = sha256(path)
                except OSError: digest = None
                skipped = {"vehicle_id": vehicle, "path": str(path), "sha256": digest,
                           "error_type": type(exc).__name__, "reason": str(exc),
                           "time_utc": datetime.now(timezone.utc).isoformat()}
                checkpoint.mkdir()
                saved = {"status": "skipped", "input_sha256": digest, "skip": skipped, "artifacts": {}}
                atomic_json(status_path, saved)
                print(f"Skipping vehicle {vehicle}. {str(exc)[:280]} and continuing", flush=True)
                return saved

        commit = stage / "commit"; commit.mkdir()
        artifacts = {}
        for filename, _ in PREPARE_TABLES:
            destination = commit / filename
            shutil.move(str(stage / filename), str(destination))
            artifacts[f"checkpoints/{vehicle}/{filename}"] = sha256(destination)
        with (commit / "episodes.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle): artifacts[row["file"]] = row["sha256"]
        for source in (stage / "audit").iterdir():
            rel = "audit/" + source.name
            artifacts[rel] = sha256(source)
            shutil.move(str(source), str(out / rel))
        shutil.move(str(stage / "episodes" / vehicle), str(out / "episodes" / vehicle))
        saved = {"status": "complete", "input_sha256": record["sha256"], "record": record, "artifacts": artifacts}
        dump_json(commit / "status.json", saved)
        os.replace(commit, checkpoint)
        return saved


def merge_checkpoints(out: Path, states: list[dict]) -> None:
    for filename, fields in PREPARE_TABLES:
        temporary = out / (filename + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
            for saved in states:
                if saved["status"] != "complete": continue
                path = out / "checkpoints" / saved["record"]["vehicle_id"] / filename
                with path.open(encoding="utf-8-sig", newline="") as source:
                    rows = csv.DictReader(source)
                    if rows.fieldnames != fields: raise ValueError(f"checkpoint header mismatch {path}")
                    writer.writerows(rows)
        os.replace(temporary, out / filename)


def prepare(args) -> None:
    inp = args.input_dir.expanduser().resolve()
    if not inp.is_dir(): raise ValueError(f"input directory not found {inp}")
    files, ignored = discover_vehicle_files(inp, args.input_format)
    if not files: raise ValueError(f"no matching input files (--input-format {args.input_format}, expected CSV or XLSX)")
    if args.vehicle_id is not None:
        files = [p for p in files if p.stem == args.vehicle_id]
        if not files: raise ValueError(f"vehicle not found {args.vehicle_id!r}. Use the full filename stem")
    ids = [p.stem for p in files]
    if len(ids) != len({v.casefold() for v in ids}):
        raise ValueError("duplicate vehicle file. Select one format or give each vehicle a unique filename")
    if any(not re.fullmatch(r"[\w ()()-]+", v) or v != v.strip() for v in ids):
        raise ValueError("invalid vehicle filename")
    if any(path.suffix.lower() == ".xlsx" for path in files): excel_reader()
    protocol, supplied = load_protocol(args.protocol_file), load_metadata(args.metadata_file)
    metadata = [metadata_for(v, supplied, args.profile) for v in ids]
    resume = getattr(args, "resume", False)
    out = safe_output(args.output_dir, inp, allow_existing=resume)
    config = {"version": VERSION, "script_sha256": sha256(Path(__file__)), "input_dir": str(inp),
              "files": [str(p.resolve()) for p in files], "metadata": metadata, "protocol": protocol,
              "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
              "openpyxl": excel_reader().__version__ if any(p.suffix.lower() == ".xlsx" for p in files) else None,
              "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                           if k not in {"func", "resume", "output_dir"}}}
    config_path = out / "prepare_config.json"
    if not config_path.exists() and any(p.name != ".prepare.lock" for p in out.iterdir()):
        raise ValueError("no per-vehicle checkpoints. Use a new directory")
    with prepare_lock(out):
        if config_path.exists():
            previous = json.loads(config_path.read_text(encoding="utf-8-sig"))
            if previous != config: raise ValueError("resume inputs or settings changed. Use a new directory")
            for filename, expected in [("protocol_used.json", protocol)]:
                if (out / filename).exists() and json.loads((out / filename).read_text(encoding="utf-8-sig")) != expected: raise ValueError("resume protocol modified")
            expected_metadata = {row["vehicle_id"]: {k: str(v) if v is not None else "" for k, v in row.items()} for row in metadata}
            if (out / "metadata_used.csv").exists() and load_metadata(out / "metadata_used.csv") != expected_metadata: raise ValueError("resume metadata modified")
        else:
            atomic_json(config_path, config)
        try:
            prepare_run(args, inp, out, files, ids, ignored, protocol, metadata)
        except BaseException as exc:
            atomic_json(out / "FAILED.json", {"status": "interrupted_or_failed_do_not_train", "error": str(exc),
                        "checkpoints_preserved": True, "resume": "repeat prepare with --resume"})
            raise


def prepare_run(args, inp, out, files, ids, ignored, protocol, metadata) -> None:
    for directory in ("episodes", "audit", "checkpoints", ".work"):
        (out / directory).mkdir(exist_ok=True)

    for abandoned in (out / ".work").iterdir():
        if abandoned.name.startswith("vehicle_"):
            interrupted = out / ".interrupted"; interrupted.mkdir(exist_ok=True)
            backup = Path(tempfile.mkdtemp(prefix="staging_", dir=interrupted))
            shutil.move(str(abandoned), str(backup / abandoned.name))
    dump_json(out / "protocol_used.json", protocol)
    dump_json(out / "dependency_graph.json", {
        "cell_hidden": ["cell_relative_recompute", "cell_spread_recompute", "raw_cell_extrema_and_ids_excluded"],
        "probe_hidden": ["probe_mean_recompute", "temp_max", "temp_min"],
        "cell_and_pack_voltage": "declared direct: jointly mask; unknown: keep/remove sensitivity; independent: retain",
        "roll_cache": "disabled"})
    write_csv(out / "metadata_used.csv", metadata, META_FIELDS)
    write_csv(out / "metadata_template.csv", metadata, META_FIELDS)
    inventory, states, skipped = [], [], []
    for i, (path, vehicle, meta) in enumerate(zip(files, ids, metadata), 1):
        print(f"[{i}/{len(files)}] Parsing vehicle {vehicle}", flush=True)
        saved = checkpoint_vehicle(path, vehicle, meta, protocol, args, out)
        states.append(saved)
        if saved["status"] == "skipped": skipped.append(saved["skip"])
        else:
            record = saved["record"]
            inventory.append(record)
            print(f" Raw {record['input_rows']} rows, {record['episodes']} episodes, {record['windows']} candidate windows", flush=True)
            for sheet in record.get("sheet_inventory", []):
                if sheet.get("invalid_component_rows_excluded", 0):
                    print(f"Motor filter excluded {sheet['invalid_component_rows_excluded']} records with invalid identifiers", flush=True)
                screening = sheet.get("storage_screening", {})
                if screening.get("cell_excluded_timepoints", 0) or screening.get("probe_excluded_timepoints", 0):
                    print(f"Storage filter excluded cells at {screening.get('cell_excluded_timepoints', 0)} timestamps, "
                          f"probes at {screening.get('probe_excluded_timepoints', 0)} timestamps. See quality audit.", flush=True)
                if screening.get("multiple_storage_excluded_timepoints", 0):
                    print(f"Multiple storage subsystems {sheet['component_ids']}. Single-pack tasks exclude cell and probe data after a second identifier appears.", flush=True)
        temporary = out / "skipped_vehicles.csv.tmp"
        write_csv(temporary, skipped, SKIP_FIELDS); os.replace(temporary, out / "skipped_vehicles.csv")
        atomic_json(out / "prepare_status.json", {"status": "running", "discovered": len(files),
                    "processed": len(states), "successful": len(inventory), "skipped": len(skipped), "last_vehicle": vehicle})
    merge_checkpoints(out, states)
    dump_json(out / "source_inventory.json", inventory)
    if not inventory: raise ValueError(f"no vehicles processed. See skipped_vehicles.csv. Last error {skipped[-1]['reason']}")
    if not (out / "split_template.json").exists(): dump_json(out / "split_template.json", {"scope": "development", "source": [], "validation": [], "target": [],
               "note": "Verify physical pack and configuration before splitting by vehicle."})
    if args.profile == "sample10": make_development_folds(out)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"}
    manifest = {"version": VERSION, "status": "prepared_development_pending_protocol_and_split",
                "storage_frame_policy": "complete_only_exclude_invalid_records_keep_vehicle_other_fields",
                "storage_subsystem_policy": "exclude_both_arrays_from_second_distinct_observed_id;retain_other_systems;no_auto_merge",
                "motor_entity_layout": "motor_values N x (M*2); each ID has speed,torque; scalar motor slots unused for three-sheet XLSX",
                "created_utc": datetime.now(timezone.utc).isoformat(), "settings": settings,
                "vehicle_count": len(inventory), "discovered_vehicle_count": len(files), "skipped_vehicle_count": len(skipped),
                "vehicle_error_policy": "exclude_known_bad_records;skip_unparseable_vehicle;continue;checkpoint_each_vehicle",
                "skipped_vehicles_sha256": sha256(out / "skipped_vehicles.csv"), "raw_rows": sum(r["input_rows"] for r in inventory),
                "source_inventory_sha256": sha256(out / "source_inventory.json"),
                "protocol_sha256": sha256(out / "protocol_used.json"),
                "metadata_sha256": sha256(out / "metadata_used.csv"),
                "episode_manifest_sha256": sha256(out / "episodes.csv"),
                "window_manifest_sha256": sha256(out / "windows.csv"),
                "script_sha256": sha256(Path(__file__)), "python": platform.python_version(),
                "numpy": np.__version__, "pandas": pd.__version__,
                "openpyxl": next((r["reader_version"] for r in inventory if r["input_format"] == "xlsx"), None),
                "input_format_counts": dict(Counter(r["input_format"] for r in inventory)),
                "ignored_excel_lock_files": ignored,
                "normalizer_fitted": False, "C_final_labels_generated": False,
                "warnings": ["Verify units, configuration and indices before interpreting special codes.",
                             "Report skipped records separately from physical faults.",
                             "Replay assumes observation and arrival times coincide.",
                             "Zero-shot windows have no additional history.",
                             "Verify resolution, relevance and coverage for ranking candidates."]}
    dump_json(out / "run_manifest.json", manifest)
    verify_data(out, allow_running=True)
    atomic_json(out / "prepare_status.json", {"status": "complete_with_skips" if skipped else "complete",
                "discovered": len(files), "processed": len(states), "successful": len(inventory), "skipped": len(skipped)})
    (out / "FAILED.json").unlink(missing_ok=True)
    print(f"Completed {out}\nProcessed {len(inventory)} vehicles, skipped {len(skipped)} vehicles. See skipped_vehicles.csv.\n"
          "Register the split in split_template.json before fitting scales.", flush=True)


def make_development_folds(out: Path) -> None:
    windows = pd.read_csv(out / "windows.csv", dtype={"vehicle_id": str})
    pools = {}
    for task in ("A_cell", "A_system", "B_cell", "C_candidate"):
        eligible = windows.loc[windows[task].map(truth)]
        present = set(eligible["vehicle_id"])
        order = [v for v in SAMPLE_ORDER if v in present]
        if task == "A_system": order += [v for v in ["4", "6"] if v in present]
        folds = []
        if len(order) >= 3:
            for i, target in enumerate(order):
                validation = order[(i+1) % len(order)]
                folds.append({"fold_id": f"{task}_target_{target}", "scope": "development",
                              "source": [v for v in order if v not in {target, validation}],
                              "validation": [validation], "target": [target]})
        counts = {}
        for v in order:
            independent = eligible.loc[(eligible["vehicle_id"] == v) & eligible["independent_window"].map(truth)]
            counts[v] = {"independent_windows": len(independent), "time_blocks": int(independent["time_block"].nunique()),
                         "main_evaluation_candidate": len(independent) >= 40 and independent["time_block"].nunique() >= 3}
        pools[task] = {"eligible_vehicle_order": order, "quality_counts": counts, "folds": folds}
    dump_json(out / "development_folds.json", {"status": "development_only_C_pending_final_labels", "tasks": pools})


def verified_split(split: dict, metadata: dict, inventory: dict, protocol: dict) -> None:
    pools = [set(map(str, split.get(role, []))) for role in ("source", "validation", "target")]
    if any(len(pool) != len(split.get(role, [])) for role, pool in zip(("source", "validation", "target"), pools)):
        raise ValueError("duplicate vehicle in split")
    if not all(pools): raise ValueError("specify training, validation and test vehicles")
    if any(pools[i] & pools[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError("vehicle splits overlap")
    all_ids = set.union(*pools)
    if all_ids - set(inventory): raise ValueError(f"unknown vehicles in split {sorted(all_ids-set(inventory))}")
    seen_groups, seen_hashes = {}, {}
    for role, pool in zip(("source", "validation", "target"), pools):
        for v in pool:
            group = metadata[v]["pack_group"]
            if group and group in seen_groups and seen_groups[group] != role:
                raise ValueError("physical pack appears in multiple splits")
            if group: seen_groups[group] = role
            digest = inventory[v]["sha256"]
            if digest in seen_hashes and seen_hashes[digest] != role: raise ValueError("duplicate export across splits")
            seen_hashes[digest] = role
    if split.get("scope") not in {"development", "confirmatory"}: raise ValueError("scope is required")
    if split["scope"] == "confirmatory":
        if protocol["status"] != "frozen": raise ValueError("field protocol not finalized")
        if not all(s["unit_verified"] for s in protocol["fields"].values()): raise ValueError("unverified field units")
        for v in all_ids:
            m = metadata[v]
            if not all(truth(m[k]) for k in ("units_verified", "configuration_verified", "index_mapping_verified")) or not m["pack_group"] or not m["configuration_id"]:
                raise ValueError(f"Confirmation {v} requires verified units, configuration, pack identity and index mapping")


def stats_from_values(values: np.ndarray, resolution_override: float | None = None) -> dict:


    if not len(values): return {"available": False, "count": 0, "center": 0., "scale": 1., "resolution": None}
    q1, center, q3 = np.percentile(values, [25, 50, 75], overwrite_input=True)
    max_abs, smallest_deviation, unique_values = 0., math.inf, set()
    resolution_exhausted = False
    for start in range(0, len(values), 1_000_000):
        chunk = np.asarray(values[start:start+1_000_000], dtype=np.float64)
        max_abs = max(max_abs, float(np.max(np.abs(chunk))))
        if not resolution_exhausted:
            unique_values.update(np.unique(np.round(chunk, 7)).tolist())
            if len(unique_values) > 1_000_000:
                unique_values.clear()
                resolution_exhausted = True
    numeric_floor = float(max(1e-7, max_abs*float(np.finfo(np.float32).eps)*4))
    for start in range(0, len(values), 1_000_000):
        deviations = np.abs(values[start:start+1_000_000]-center)
        positive_deviations = deviations[deviations>numeric_floor]
        if len(positive_deviations): smallest_deviation = min(smallest_deviation, float(positive_deviations.min()))
    diffs = np.diff(sorted(unique_values))
    positive = diffs[diffs > numeric_floor]
    observed_resolution = float(np.percentile(positive, 5)) if len(positive) else None
    resolution = float(resolution_override) if resolution_override is not None else observed_resolution
    if resolution is not None and resolution <= 0: raise ValueError("resolution must be positive")
    spread = float(q3-q1)

    nonzero_spread = smallest_deviation if math.isfinite(smallest_deviation) else numeric_floor
    scale = float(max(spread if spread > numeric_floor else nonzero_spread, resolution or numeric_floor, numeric_floor))
    return {"available": math.isfinite(smallest_deviation) or resolution is not None,
            "count": len(values), "center": float(center), "scale": scale,
            "iqr": spread, "resolution": resolution,
            "resolution_status": "verified_override" if resolution_override is not None else
            ("source_empirical_unique_limit_exceeded" if resolution_exhausted else "source_empirical_candidate"),
            "constant": not math.isfinite(smallest_deviation), "numeric_floor": numeric_floor}


def robust_stats(parts: list[np.ndarray], resolution_override: float | None = None) -> dict:
    values = np.concatenate(parts).astype(np.float64) if parts else np.empty(0)
    return stats_from_values(values[np.isfinite(values)], resolution_override)


def source_field_parts(data_dir: Path, episode_files: list[str], name: str, allowed_spans: dict | None = None):
    for file in episode_files:
        with np.load(data_dir / file, allow_pickle=False) as z:
            allowed = None
            if allowed_spans is not None:
                if file not in allowed_spans: continue
                times = z["raw_time_ns"]
                allowed = np.zeros(len(times), bool)
                for start, end in allowed_spans[file]: allowed |= (times >= start) & (times <= end)
            if name in MOTOR_FIELDS and "motor_values" in z:
                j = MOTOR_FIELDS.index(name)
                valid = z["motor_valid"][:, j::len(MOTOR_FIELDS)]
                if allowed is not None: valid &= allowed[:, None]
                yield z["motor_values"][:, j::len(MOTOR_FIELDS)][valid]
            elif name in SCALAR_NAMES:
                j = SCALAR_NAMES.index(name)
                valid = z["scalar_valid"][:, j]
                if allowed is not None: valid &= allowed
                yield z["scalar_values"][:, j][valid]
            elif name in {"cell", "probe"}:
                valid = z[f"{name}_valid"]
                if allowed is not None: valid &= allowed[:, None]
                yield z[f"{name}_values"][valid]
            elif name in {"cell_relative", "cell_spread"}:
                a, valid = z["cell_values"], z["cell_valid"]
                if allowed is not None: valid &= allowed[:, None]
                for start in range(0, len(a), 1024):
                    chunk, mask = a[start:start+1024], valid[start:start+1024]
                    enough = mask.sum(axis=1) >= 2
                    chunk, mask = chunk[enough], mask[enough]
                    if not len(chunk): continue
                    visible = np.where(mask, chunk, np.nan)
                    if name == "cell_relative":
                        yield (chunk-np.nanmedian(visible, axis=1)[:, None])[mask]
                    else: yield np.nanmax(visible, axis=1)-np.nanmin(visible, axis=1)
            else:
                a, valid = z["probe_values"], z["probe_valid"]
                if allowed is not None: valid &= allowed[:, None]
                count = valid.sum(axis=1)
                yield np.where(valid, a, 0).sum(axis=1)[count>0]/count[count>0]


def fit_scaler(data_dir: Path, source_ids: list[str], protocol: dict, work_dir: Path | None = None,
               allowed_spans: dict | None = None) -> dict:

    episodes = pd.read_csv(data_dir / "episodes.csv", dtype={"vehicle_id": str})
    episodes = episodes.loc[episodes["vehicle_id"].isin(source_ids)]
    stats = {}
    episode_files = episodes["file"].drop_duplicates().tolist()
    names = SCALAR_NAMES + ["cell", "probe", "cell_relative", "cell_spread", "probe_mean"]
    for name in names:
        spec = protocol["fields"].get(name, {})
        override = spec.get("resolution")
        if override is not None and not spec.get("unit_verified"):
            raise ValueError("manual resolution requires verified training units")
        with tempfile.TemporaryDirectory(prefix="coral_source_stats_", dir=work_dir) as temp:
            scratch = Path(temp) / "values.bin"
            count = 0
            with scratch.open("wb") as f:
                for part in source_field_parts(data_dir, episode_files, name, allowed_spans):
                    vals = np.asarray(part, np.float32)
                    vals = vals[np.isfinite(vals)]
                    vals.tofile(f)
                    count += len(vals)
            if count:
                disk = np.memmap(scratch, mode="r+", dtype=np.float32, shape=(count,))
                stats[name] = stats_from_values(disk, override)
                disk.flush()
                del disk
            else: stats[name] = robust_stats([], override)
        print(f"Training scale {name}: {stats[name]['count']} observed targets", flush=True)

    return {"version": VERSION, "source_vehicles": sorted(source_ids), "fit_pool": "source_original_valid_observations_only",
            "fields": stats, "cell_scale_shared": True, "target_statistics_used": False,
            "motor_scale_shared_by_field": True,
            "registered_window_budget_used": allowed_spans is not None}


def checked_inventory(data: Path, run: dict) -> dict:
    path = data / "source_inventory.json"
    if "source_inventory_sha256" in run and sha256(path) != run["source_inventory_sha256"]:
        raise ValueError("source inventory modified")
    if "skipped_vehicles_sha256" in run and sha256(data / "skipped_vehicles.csv") != run["skipped_vehicles_sha256"]:
        raise ValueError("skipped vehicle manifest modified")
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    for record in records:
        if "source_reference_file" in record and sha256(data / record["source_reference_file"]) != record["source_reference_sha256"]:
            raise ValueError("workbook provenance file modified")
    return {r["vehicle_id"]: r for r in records}


def require_completed_prepare(data: Path) -> None:
    state = data / "prepare_status.json"
    if (data / "FAILED.json").exists() or (state.exists() and json.loads(state.read_text(encoding="utf-8-sig"))["status"] not in {"complete", "complete_with_skips"}):
        raise ValueError("preprocessing incomplete. Resume preparation first")


def fit(args) -> None:
    data = args.data_dir.expanduser().resolve()
    require_completed_prepare(data)
    run = json.loads((data / "run_manifest.json").read_text(encoding="utf-8-sig"))
    protocol = json.loads((data / "protocol_used.json").read_text(encoding="utf-8-sig"))
    if sha256(data / "protocol_used.json") != run["protocol_sha256"]: raise ValueError("protocol changed. Prepare a new dataset")
    if sha256(data / "metadata_used.csv") != run["metadata_sha256"]: raise ValueError("metadata changed. Prepare with metadata_template.csv")
    if sha256(data / "episodes.csv") != run["episode_manifest_sha256"] or sha256(data / "windows.csv") != run["window_manifest_sha256"]:
        raise ValueError("episode or window manifest modified")
    split_doc = json.loads(args.split_file.read_text(encoding="utf-8-sig"))
    if args.fold_id:
        folds = [f for task in split_doc["tasks"].values() for f in task["folds"] if f["fold_id"] == args.fold_id]
        if len(folds) != 1: raise ValueError("expected a unique fold_id")
        split_doc = folds[0]
    split = {**split_doc, **{k: list(map(str, split_doc.get(k, []))) for k in ("source", "validation", "target")}}
    if run["settings"]["profile"] == "sample10" and split["scope"] == "confirmatory":
        raise ValueError("development examples cannot be used for confirmation")
    metadata = load_metadata(data / "metadata_used.csv")
    inventory = checked_inventory(data, run)
    verified_split(split, metadata, inventory, protocol)
    episodes = pd.read_csv(data / "episodes.csv", dtype={"vehicle_id": str})
    for row in episodes.loc[episodes["vehicle_id"].isin(split["source"])].drop_duplicates("file").itertuples():
        if sha256(data / row.file) != row.sha256: raise ValueError("training episode modified")
    allowed_spans = None
    if args.source_window_file:
        ids = pd.read_csv(args.source_window_file, dtype=str)["window_id"].tolist()
        if not ids or len(set(ids)) != len(ids): raise ValueError("empty or duplicate training windows")
        windows = pd.read_csv(data / "windows.csv", dtype={"vehicle_id": str})
        selected = windows.loc[windows["window_id"].isin(ids)]
        if len(selected) != len(ids): raise ValueError("unknown training window")
        if set(selected["vehicle_id"]) != set(split["source"]): raise ValueError("window budget must cover exactly the training vehicles")
        if not selected["independent_window"].map(truth).all(): raise ValueError("budget windows overlap")
        for _, vehicle_windows in selected.groupby("vehicle_id"):
            vehicle_windows = vehicle_windows.sort_values("span_start_ns")
            if np.any(vehicle_windows["span_start_ns"].to_numpy()[1:] <= vehicle_windows["span_end_ns"].to_numpy()[:-1]):
                raise ValueError("training input and prediction spans overlap")
        file_lookup = dict(zip(episodes["episode_id"], episodes["file"]))
        allowed_spans = {}
        for w in selected.itertuples():
            allowed_spans.setdefault(file_lookup[w.episode_id], []).append((int(w.span_start_ns), int(w.span_end_ns)))
    out = safe_output(args.output_dir, data)
    scaler = fit_scaler(data, split["source"], protocol, out, allowed_spans)
    scaler["source_window_manifest_sha256"] = sha256(args.source_window_file) if args.source_window_file else None
    scaler["source_sha256"] = {v: inventory[v]["sha256"] for v in split["source"]}
    scaler["protocol_sha256"] = run["protocol_sha256"]
    scaler["metadata_sha256"] = sha256(data / "metadata_used.csv")
    scaler["split"] = split
    dump_json(out / "source_scaler.json", scaler)
    dump_json(out / "split_used.json", split)
    dump_json(out / "fit_validation.json", {"status": "passed", "source_target_disjoint": True,
               "known_pack_groups_disjoint": True, "scope": split["scope"],
               "unverified_pack_identity_vehicles": [v for v in sum([split[k] for k in ("source", "validation", "target")], []) if not metadata[v]["pack_group"]],
               "scaler_sha256": sha256(out / "source_scaler.json"),
               "C_tie_resolution": scaler["fields"]["cell"]["resolution"],
               "neural_pipeline_checked": False})
    print(f"Training scaler saved to {out}", flush=True)


def normalize(values: np.ndarray, visible: np.ndarray, stats: dict) -> np.ndarray:
    result = np.zeros(values.shape, np.float32)
    if stats["available"]:
        result[visible] = (values[visible]-stats["center"])/stats["scale"]
    return result


def make_input(ep: dict, start: int, end: int, scaler: dict, scenario: str = "none", seed: int = 17,
               fraction: float = .3, block_seconds: int = 60, subsystem: str = "Cell",
               pack_voltage_policy: str = "keep") -> tuple[dict, dict]:


    if scenario not in {"none", "point", "tail", "cell", "subsystem"}: raise ValueError("unknown masking scenario")
    if not 0 < fraction <= 1: raise ValueError("mask fraction must be in (0, 1]")
    if start < 0 or end < start or end >= len(ep["grid_time_ns"]): raise ValueError("input index out of range")
    grid = ep["grid_time_ns"][start:end+1]
    groups = align_episode(ep, grid)
    rng = np.random.default_rng(seed)
    active = groups_for(ep)
    numeric_groups = tuple(g for g in active if g != "category")
    masks = {g: np.zeros(groups[g]["visible"].shape, bool) for g in active}
    if scenario == "point":
        available = [(g, j) for g in numeric_groups for j in np.flatnonzero(groups[g]["original"][-1])]
        if available:
            for i in rng.choice(len(available), max(1, math.ceil(len(available)*fraction)), replace=False):
                g, j = available[i]
                masks[g][-1, j] = True
    elif scenario == "tail":
        tail = grid > grid[-1]-block_seconds*1_000_000_000
        for g in numeric_groups: masks[g][tail] = True
    elif scenario == "cell":
        nc = groups["cell"]["values"].shape[1]
        if nc:
            selected = rng.choice(nc, max(1, math.ceil(nc*fraction)), replace=False)
            masks["cell"][:, selected] = True
    elif scenario == "subsystem":
        if subsystem == "Cell": masks["cell"][:] = True
        elif subsystem == "Motor":
            for name in ("motor_speed", "motor_torque"): masks["scalar"][:, SCALAR_NAMES.index(name)] = True
            if "motor" in masks: masks["motor"][:] = True
        elif subsystem == "Pack":
            masks["cell"][:] = True
            masks["probe"][:] = True
            for j, name in enumerate(SCALAR_NAMES):
                if SCALARS[name][2] == "Pack": masks["scalar"][:, j] = True
        else: raise ValueError("subsystem must be Cell, Motor or Pack")


    direct = str(ep["pack_voltage_dependency"]) == "direct"
    if direct:
        primary_pack_hidden = masks["scalar"][:, SCALAR_NAMES.index("pack_voltage")].copy()
        masks["cell"][primary_pack_hidden] = True

    for g in active:
        idx = groups[g]["raw_index"]
        for j in range(idx.shape[1]):
            hidden = idx[:, j][masks[g][:, j] & (idx[:, j] >= 0)]
            if len(hidden): masks[g][:, j] |= np.isin(idx[:, j], hidden)
    if np.any(masks["probe"]):
        rows = masks["probe"].any(axis=1)
        for name in ("temp_max", "temp_min"): masks["scalar"][rows, SCALAR_NAMES.index(name)] = True
    cell_hidden_rows = masks["cell"].any(axis=1)
    if direct or pack_voltage_policy == "remove":
        masks["scalar"][cell_hidden_rows, SCALAR_NAMES.index("pack_voltage")] = True

    idx = groups["scalar"]["raw_index"]
    for j in range(idx.shape[1]):
        hidden = idx[:, j][masks["scalar"][:, j] & (idx[:, j] >= 0)]
        if len(hidden): masks["scalar"][:, j] |= np.isin(idx[:, j], hidden)
    if pack_voltage_policy not in {"keep", "remove"}: raise ValueError("pack voltage policy must be keep or remove")
    inputs = {"elapsed_seconds": ((grid-grid[-1])/1e9).astype(np.float32)}
    inputs["cell_exists"] = np.ones(ep["cell_values"].shape[1], bool)
    inputs["probe_exists"] = np.ones(ep["probe_values"].shape[1], bool)
    if "motor" in groups: inputs["motor_exists"] = np.ones(len(ep["motor_ids"]), bool)
    labels = {}
    for g in active:
        a = groups[g]
        visible = a["visible"] & ~masks[g]
        if g == "scalar":
            visible &= np.array([scaler["fields"][name]["available"] for name in SCALAR_NAMES])[None, :]
        elif g == "motor":
            visible &= np.tile([scaler["fields"][name]["available"] for name in MOTOR_FIELDS], len(ep["motor_ids"]))[None, :]
        elif g in {"cell", "probe"} and not scaler["fields"][g]["available"]:
            visible[:] = False

        inputs[f"{g}_visible"] = visible
        inputs[f"{g}_original"] = a["original"] & visible
        inputs[f"{g}_carried"] = a["carried"] & visible
        inputs[f"{g}_age_seconds"] = np.where(visible, a["age_seconds"], -1).astype(np.float32)
        inputs[f"{g}_artificial_mask"] = masks[g]
        inputs[f"{g}_unavailable"] = ~a["visible"] & ~masks[g]
        if g == "scalar":
            vals = np.zeros(a["values"].shape, np.float32)
            for j, name in enumerate(SCALAR_NAMES): vals[:, j] = normalize(a["values"][:, j], visible[:, j], scaler["fields"][name])
        elif g == "motor":
            vals = np.zeros(a["values"].shape, np.float32)
            for j in range(vals.shape[1]):
                name = MOTOR_FIELDS[j % len(MOTOR_FIELDS)]
                vals[:, j] = normalize(a["values"][:, j], visible[:, j], scaler["fields"][name])
        elif g == "category": vals = np.where(visible, a["values"], -1).astype(np.int32)
        else: vals = normalize(a["values"], visible, scaler["fields"][g])
        inputs[f"{g}_values"] = vals
        target_mask = masks[g] & a["original"]
        labels[g] = {"values": np.where(target_mask, a["values"], np.nan), "target_mask": target_mask,
                     "raw_index": np.where(target_mask, a["raw_index"], -1)}

    cell = groups["cell"]["values"]
    cm = inputs["cell_visible"]
    relative = np.zeros(cell.shape, np.float32)
    spread = np.zeros(len(grid), np.float32)
    spread_valid = cm.sum(axis=1) >= 2
    for i in range(len(grid)):
        if cm[i].any(): relative[i, cm[i]] = cell[i, cm[i]]-np.median(cell[i, cm[i]])
        if spread_valid[i]: spread[i] = np.ptp(cell[i, cm[i]])
    inputs["cell_relative"] = normalize(relative, cm, scaler["fields"]["cell_relative"])
    inputs["cell_spread"] = normalize(spread, spread_valid, scaler["fields"]["cell_spread"])
    inputs["cell_spread_visible"] = spread_valid
    probe, pm = groups["probe"]["values"], inputs["probe_visible"]
    count = pm.sum(axis=1)
    mean = np.divide(np.where(pm, probe, 0).sum(axis=1), count, out=np.zeros(len(grid), np.float32), where=count>0)
    inputs["probe_mean"] = normalize(mean, count>0, scaler["fields"]["probe_mean"])
    inputs["probe_mean_visible"] = count > 0
    return inputs, labels


def source_reference(ep: dict, group: str, index: int, column: int) -> tuple[str, int]:

    row_key, sheet_key = f"raw_{group}_source_row", f"raw_{group}_source_sheet"
    if row_key not in ep: return "", int(ep["raw_row"][index])
    position = (index, column) if ep[row_key].ndim == 2 else index
    row, sheet = int(ep[row_key][position]), int(ep[sheet_key][position])
    names = ep.get("source_sheet_names", np.array([""]))
    return str(names[sheet]) if 0 <= sheet < len(names) else "", row


def prediction_target(ep: dict, cutoff: int, horizon_seconds: int, tolerance_seconds: int = 15) -> dict:

    result = {}
    target = np.array([cutoff+horizon_seconds*1_000_000_000], np.int64)
    for g in (g for g in groups_for(ep) if g != "category"):
        values, valid = ep[f"{g}_values"], ep[f"{g}_valid"]
        y = np.full(values.shape[1], np.nan, np.float32)
        rows = np.full(values.shape[1], -1, np.int64)
        spans = np.full(values.shape[1], np.nan, np.float32)
        source_rows = np.full(values.shape[1], -1, np.int64)
        source_sheets = [""] * values.shape[1]
        for j in range(values.shape[1]):
            index = future_match(ep["raw_time_ns"], valid[:, j], target, cutoff, tolerance_seconds)[0]
            if index >= 0:
                y[j], rows[j] = values[index, j], ep["raw_row"][index]
                spans[j] = (ep["raw_time_ns"][index]-cutoff)/1e9
                source_sheets[j], source_rows[j] = source_reference(ep, g, int(index), j)
        result[g] = {"values": y, "valid": np.isfinite(y), "raw_row": rows, "actual_horizon_seconds": spans,
                     "source_sheet": np.asarray(source_sheets), "source_row": source_rows}
        if g == "motor":
            result[g].update(component_id=np.repeat(ep["motor_ids"], len(MOTOR_FIELDS)),
                             field_name=np.tile(np.asarray(MOTOR_FIELDS), len(ep["motor_ids"])))
    cells = result["cell"]["values"]
    mask = result["cell"]["valid"]

    matched = future_match(ep["raw_time_ns"], ep["cell_valid"].mean(axis=1) >= .9 if len(cells) else np.zeros(len(ep["raw_time_ns"]), bool), target, cutoff, tolerance_seconds)[0]
    result["cell_relative"] = {"values": np.full(cells.shape, np.nan, np.float32), "valid": np.zeros(cells.shape, bool), "raw_row": -1}
    if matched >= 0:
        vals, mask = ep["cell_values"][matched], ep["cell_valid"][matched]
        relative = np.where(mask, vals-np.median(vals[mask]), np.nan)
        result["cell_relative"] = {"values": relative, "valid": mask, "raw_row": int(ep["raw_row"][matched])}
        sheet, row = source_reference(ep, "cell", int(matched), 0)
        result["cell_relative"].update(source_sheet=sheet, source_row=row)
        result["cell_spread"] = float(np.ptp(vals[mask]))
    else: result["cell_spread"] = None
    return result


def ranking_target(ep: dict, cutoff: int, horizon_seconds: int, resolution: float | None,
                   tolerance_seconds: int = 15, min_future_fraction: float = .7,
                   min_cell_fraction: float = .9) -> dict:

    if resolution is None or resolution <= 0: raise ValueError("ranking requires training voltage resolution")
    a, valid = ep["cell_values"], ep["cell_valid"]
    ncell = a.shape[1]
    if not ncell: return {"eligible": False, "reason": "no_cell_structure"}
    step = int(ep["grid_seconds"])
    if horizon_seconds <= 0 or horizon_seconds % step: raise ValueError("ranking span must align with the grid")
    targets = np.arange(cutoff+step*1_000_000_000, cutoff+(horizon_seconds+step)*1_000_000_000, step*1_000_000_000, dtype=np.int64)
    index = future_match(ep["raw_time_ns"], valid.mean(axis=1) >= min_cell_fraction, targets, cutoff, tolerance_seconds)
    index = index[index >= 0]
    if len(index)/len(targets) < min_future_fraction:
        return {"eligible": False, "reason": "future_coverage", "future_fraction": len(index)/len(targets)}
    hits, denominators = np.zeros(ncell), np.zeros(ncell)
    for i in index:
        mask = valid[i]
        threshold = np.percentile(a[i, mask], 10)
        hits += mask & (a[i] <= threshold+resolution)
        denominators += mask
    eligible_cells = denominators >= math.ceil(len(index)*min_future_fraction)
    r = np.divide(hits, denominators, out=np.zeros(ncell), where=denominators>0)
    vals = r[eligible_cells]
    k = math.ceil(.1*len(vals))
    reason = "ok"
    if not len(vals) or np.allclose(vals, vals[0], rtol=0, atol=1e-12) or not np.any(vals > 0): reason = "degenerate_relevance"
    R = eligible_cells & (r>0) & (r>=np.percentile(vals, 90)) if len(vals) else np.zeros(ncell, bool)
    references = [source_reference(ep, "cell", int(i), 0) for i in index]
    return {"eligible": reason == "ok", "reason": reason, "relevance": r.astype(np.float32),
            "eligible_cells": eligible_cells, "relevant_set": R, "k": k,
            "raw_rows": ep["raw_row"][index], "raw_times_ns": ep["raw_time_ns"][index],
            "source_sheets": np.asarray([r[0] for r in references]), "source_rows": np.asarray([r[1] for r in references], np.int64),
            "future_fraction": len(index)/len(targets), "observed_timepoints": len(index),
            "interpretation": "valid_observation_timepoint_fraction_not_elapsed_duration"}


def assert_support_before_query(support_spans: list[tuple[int, int]], query_input_start: int) -> None:

    for start, end in support_spans:
        if end < start or end >= query_input_start: raise ValueError("support and query spans overlap")


def assert_same_inputs(before: dict, after: dict, label: str) -> None:
    if set(before) != set(after): raise ValueError(f"{label} scaler input mismatch")
    for key in before:
        if not np.array_equal(before[key], after[key], equal_nan=True):
            raise ValueError(f"{label}. {key} read a disallowed value")


def check_window_counterfactuals(ep: dict, start: int, end: int, scaler: dict) -> dict:

    cutoff = int(ep["grid_time_ns"][end])
    base, _ = make_input(ep, start, end, scaler)
    changed = {k: v.copy() for k, v in ep.items()}
    future = ep["raw_time_ns"] > cutoff
    for group in groups_for(ep):
        changed[f"{group}_values"][future] = 123456
        changed[f"{group}_valid"][future] = False
    counter, _ = make_input(changed, start, end, scaler)
    assert_same_inputs(base, counter, "future values and quality flags")

    changed = {k: v.copy() for k, v in ep.items()}
    for group in groups_for(ep): changed[f"{group}_values"][~ep[f"{group}_valid"]] = -98765
    counter, _ = make_input(changed, start, end, scaler)
    assert_same_inputs(base, counter, "missing value placeholders")
    scenarios = [("point", "Cell"), ("tail", "Cell"), ("cell", "Cell"),
                 ("subsystem", "Cell"), ("subsystem", "Motor"), ("subsystem", "Pack")]
    targets = {}
    for scenario, subsystem in scenarios:
        for policy in ("keep", "remove"):
            original, labels = make_input(ep, start, end, scaler, scenario, subsystem=subsystem,
                                          pack_voltage_policy=policy)
            changed = {k: v.copy() for k, v in ep.items()}
            n_targets = 0
            for group, data in labels.items():
                i, j = np.where(data["target_mask"])
                rows = data["raw_index"][i, j]
                changed[f"{group}_values"][rows, j] += 500
                n_targets += len(rows)
            counter, _ = make_input(changed, start, end, scaler, scenario, subsystem=subsystem,
                                    pack_voltage_policy=policy)
            assert_same_inputs(original, counter, f"Hidden value check {scenario}/{subsystem}/{policy}")
            targets[f"{scenario}/{subsystem}/{policy}"] = n_targets
    permutation = np.arange(ep["cell_values"].shape[1])[::-1]
    changed = dict(ep)
    for suffix in ("values", "valid", "quality"): changed[f"cell_{suffix}"] = ep[f"cell_{suffix}"][:, permutation]
    counter, _ = make_input(changed, start, end, scaler)
    for key in base:
        expected = base[key][:, permutation] if key.startswith("cell_") and base[key].ndim == 2 else base[key]
        if not np.array_equal(expected, counter[key], equal_nan=True): raise ValueError(f"After cell permutation {key} mismatch")
    if "motor_values" in ep:
        order = np.arange(len(ep["motor_ids"]))[::-1]
        columns = (order[:, None]*len(MOTOR_FIELDS)+np.arange(len(MOTOR_FIELDS))).ravel()
        changed = dict(ep)
        changed["motor_ids"] = ep["motor_ids"][order]
        for suffix in ("values", "valid", "quality"):
            changed[f"motor_{suffix}"] = ep[f"motor_{suffix}"][:, columns]
        counter, _ = make_input(changed, start, end, scaler)
        for key in base:
            expected = base[key][:, columns] if key.startswith("motor_") and base[key].ndim == 2 else base[key]
            if not np.array_equal(expected, counter[key], equal_nan=True): raise ValueError(f"After motor permutation {key} mismatch")
    return {"future_counterfactual": True, "placeholder_counterfactual": True,
            "masked_scenarios_checked": len(targets), "artificial_original_target_counts": targets,
            "cell_permutation": True, "motor_permutation": "motor_values" in ep}


def validate_inputs(args) -> None:
    data = args.data_dir.expanduser().resolve()
    require_completed_prepare(data)
    run = json.loads((data / "run_manifest.json").read_text(encoding="utf-8-sig"))
    scaler = json.loads(args.scaler_file.read_text(encoding="utf-8-sig"))
    for filename, key in [("protocol_used.json", "protocol_sha256"), ("metadata_used.csv", "metadata_sha256"),
                          ("episodes.csv", "episode_manifest_sha256"), ("windows.csv", "window_manifest_sha256")]:
        if sha256(data / filename) != run[key]: raise ValueError(f"{filename} differs from frozen run")
    if scaler["protocol_sha256"] != run["protocol_sha256"] or scaler["metadata_sha256"] != run["metadata_sha256"]:
        raise ValueError("scaler and preprocessing metadata mismatch")
    inventory = checked_inventory(data, run)
    for vehicle, digest in scaler["source_sha256"].items():
        if inventory[vehicle]["sha256"] != digest: raise ValueError("scaler source mismatch")
    windows = pd.read_csv(data / "windows.csv", dtype={"vehicle_id": str})
    episodes = pd.read_csv(data / "episodes.csv", dtype={"vehicle_id": str})
    lookup = {r.episode_id: r for r in episodes.itertuples()}
    samples = []
    for _, rows in windows.groupby("vehicle_id", sort=True):
        indices = np.unique(np.linspace(0, len(rows)-1, min(args.windows_per_vehicle, len(rows)), dtype=int))
        samples.extend(rows.iloc[indices].itertuples())
    out = safe_output(args.output_dir, data)
    checks, errors = [], []

    by_file = {}
    for window in samples: by_file.setdefault(lookup[window.episode_id].file, []).append(window)
    resolution = scaler["fields"]["cell"]["resolution"]
    for filename, selected in by_file.items():
        if sha256(data / filename) != lookup[selected[0].episode_id].sha256: raise ValueError("archive version mismatch")
        archive = open_episode(data / filename)
        for window in selected:
            print(f"Checking {window.vehicle_id} / {window.window_id}", flush=True)
            record = {"vehicle_id": window.vehicle_id, "window_id": window.window_id}
            try:
                ep = slice_episode(archive, lookup[window.episode_id])
                record.update(check_window_counterfactuals(ep, int(window.input_index_start), int(window.input_index_end), scaler))
                cutoff = int(window.input_end_ns)
                prediction = prediction_target(ep, cutoff, int(window.horizon_seconds), run["settings"]["future_tolerance_seconds"])
                time_by_row = dict(zip(ep["raw_row"].tolist(), ep["raw_time_ns"].tolist()))
                prediction_groups = tuple(g for g in groups_for(ep) if g != "category")
                for group in prediction_groups:
                    target = prediction[group]
                    for row in target["raw_row"][target["valid"]]:
                        if time_by_row[int(row)] <= cutoff: raise ValueError("forecast label must be a future observation")
                record["B_real_future_targets"] = sum(int(prediction[g]["valid"].sum()) for g in prediction_groups)
                if resolution is not None:
                    ranking = ranking_target(ep, cutoff, int(window.horizon_seconds), resolution,
                                             run["settings"]["future_tolerance_seconds"],
                                             run["settings"]["min_future_fraction"], run["settings"]["min_cell_fraction"])
                    if "raw_rows" in ranking:
                        if len(np.unique(ranking["raw_rows"])) != len(ranking["raw_rows"]): raise ValueError("ranking labels reuse raw observations")
                        if np.any(ranking["raw_times_ns"] <= cutoff): raise ValueError("ranking labels include past observations")
                    record["C_status"] = ranking["reason"]
                else: record["C_status"] = "source_resolution_unavailable"
                record["status"] = "passed"
            except ValueError as exc:
                record.update(status="failed", error=str(exc))
                errors.append(record)
            checks.append(record)
    report = {"status": "passed" if checks and not errors else "failed", "windows_checked": len(checks),
              "vehicles_checked": len(set(c["vehicle_id"] for c in checks)), "checks": checks,
              "script_sha256": sha256(Path(__file__)), "scaler_sha256": sha256(args.scaler_file),
              "scope": "sampled_frozen_preprocessing_inputs_and_real_labels",
              "sampling": "first_middle_last_index_without_using_model_scores",
              "raw_source_reparse_counterfactual_checked": False, "neural_pipeline_checked": False,
              "note": "Insufficient or degenerate labels affect ranking eligibility."}
    dump_json(out / "input_validation.json", report)
    if errors or not checks: raise ValueError(f"input validation failed. See {out / 'input_validation.json'}")
    print(f"Input checks passed for {len(checks)} windows. Report {out / 'input_validation.json'}", flush=True)


def verify_data(data: Path, allow_running: bool = False) -> dict:
    if not allow_running: require_completed_prepare(data)
    episodes = pd.read_csv(data / "episodes.csv", dtype={"vehicle_id": str})
    windows = pd.read_csv(data / "windows.csv", dtype={"vehicle_id": str})
    if episodes["episode_id"].duplicated().any() or windows["window_id"].duplicated().any():
        raise ValueError("duplicate episode or window ID")
    episode_ids = set(episodes["episode_id"])
    if set(windows["episode_id"])-episode_ids: raise ValueError("window references unknown episode")
    checked = 0
    run = json.loads((data / "run_manifest.json").read_text(encoding="utf-8-sig"))
    checked_inventory(data, run)
    for filename, rows in episodes.groupby("file", sort=False):
        if sha256(data / filename) != rows.iloc[0]["sha256"]: raise ValueError("archive digest mismatch")
        archive = open_episode(data / filename)
        for r in rows.itertuples():
            ep = slice_episode(archive, r)
            if not np.all(np.diff(ep["raw_time_ns"]) >= 0): raise ValueError("timestamps out of order")
            if not np.all(np.diff(ep["raw_time_ns"]) <= run["settings"]["episode_gap_seconds"]*1e9):
                raise ValueError("episode crosses a long gap")
            aligned = align_episode(ep)
            if "motor_values" in ep:
                if ep["motor_values"].shape[1] != len(ep["motor_ids"])*len(MOTOR_FIELDS) or len(set(ep["motor_ids"])) != len(ep["motor_ids"]):
                    raise ValueError("motor IDs and feature dimensions differ")
            for g in groups_for(ep):
                row_key, sheet_key = f"raw_{g}_source_row", f"raw_{g}_source_sheet"
                if row_key in ep:
                    legal = ep[f"{g}_valid"] if ep[row_key].ndim == 2 else ep[f"{g}_valid"].any(axis=1)
                    if np.any(legal & ((ep[row_key] < 1) | (ep[sheet_key] < 0) | (ep[sheet_key] >= len(ep["source_sheet_names"])) )):
                        raise ValueError("missing worksheet or row provenance")
                a = aligned[g]
                if np.any(a["original"] & a["carried"]): raise ValueError("observation and fill flags overlap")
                for j in range(a["visible"].shape[1]):
                    mask = a["visible"][:, j]
                    if np.any(ep["raw_time_ns"][a["raw_index"][mask, j]] > aligned["time_ns"][mask]):
                        raise ValueError("input references a future record")
                if np.any(a["carried"] & (a["age_seconds"] > int(ep["carry_seconds"]))): raise ValueError("forward fill exceeds threshold")
            checked += 1
    for _, group in windows.loc[windows["independent_window"].map(truth)].groupby(["vehicle_id", "input_seconds", "horizon_seconds"]):
        group = group.sort_values("span_start_ns")
        if np.any(group["span_start_ns"].to_numpy()[1:] <= group["span_end_ns"].to_numpy()[:-1]):
            raise ValueError("independent windows overlap")
    if len(windows) and not np.all(windows["label_start_ns"] > windows["input_end_ns"]): raise ValueError("invalid future label boundary")
    report = {"status": "passed", "episodes_checked": checked, "candidate_windows": len(windows),
              "causal_raw_reference_checked": True, "carry_age_checked": True, "independent_spans_checked": True,
              "source_row_files_hash_checked": "source_inventory_sha256" in run,
              "candidate_windows_are_not_confirmatory_results": True, "neural_pipeline_checked": False,
              "note": "Validate batches and model outputs separately."}
    dump_json(data / "preprocess_validation.json", report)
    return report


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CORAL causal preprocessing and input validation")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("inspect", help="Inspect workbook headers and save a format report")
    q.add_argument("--input-file", type=Path, required=True)
    q.add_argument("--output-dir", type=Path, required=True)
    q.add_argument("--excel-header-row", type=int, default=1)
    q.set_defaults(func=inspect_workbook)
    q = sub.add_parser("prepare", help="Parse and audit records, segment episodes and generate windows")
    q.add_argument("--input-dir", type=Path, required=True)
    q.add_argument("--output-dir", type=Path, required=True)
    q.add_argument("--profile", choices=["population", "sample10"], default="population")
    q.add_argument("--resume", action="store_true", help="Reuse verified vehicle checkpoints with identical settings and input files")
    q.add_argument("--protocol-file", type=Path)
    q.add_argument("--metadata-file", type=Path)
    q.add_argument("--vehicle-id", help="Restrict inspection to this vehicle filename stem")
    q.add_argument("--input-format", choices=["auto", "csv", "xlsx"], default="auto", help="Read CSV or XLSX files recursively and ignore temporary workbooks")
    q.add_argument("--excel-layout", choices=["auto", "single", "vehicle-sheets"], default="auto", help="Select automatic detection, three sheets joined by timestamp or a single sheet")
    q.add_argument("--sheet-name", help="Read one named worksheet")
    q.add_argument("--excel-header-row", type=int, default=1, help="One-based Excel header row")
    q.add_argument("--excel-time-encoding", choices=["datetime", "serial"], default="datetime", help="Use serial only for verified Excel serial dates")
    q.add_argument("--encoding", default="utf-8-sig", help="CSV encoding")
    q.add_argument("--timezone", default="Asia/Shanghai")
    q.add_argument("--grid-seconds", type=int, choices=[10, 30], default=10)
    q.add_argument("--carry-seconds", type=int, default=20)
    q.add_argument("--episode-gap-seconds", type=int, default=60)
    q.add_argument("--input-seconds", type=int, nargs="+", default=[300])
    q.add_argument("--horizons", type=int, nargs="+", default=[300])
    q.add_argument("--stride-seconds", type=int, default=60)
    q.add_argument("--future-tolerance-seconds", type=int, default=15)
    q.add_argument("--min-observed-fraction", type=float, default=.7)
    q.add_argument("--min-cell-fraction", type=float, default=.9)
    q.add_argument("--min-future-fraction", type=float, default=.7)
    q.set_defaults(func=prepare)
    q = sub.add_parser("fit", help="Fit scales using registered training vehicles")
    q.add_argument("--data-dir", type=Path, required=True)
    q.add_argument("--split-file", type=Path, required=True)
    q.add_argument("--fold-id", help="Select a fold from development_folds.json")
    q.add_argument("--source-window-file", type=Path, help="Restrict statistics to nonoverlapping windows in a CSV manifest")
    q.add_argument("--output-dir", type=Path, required=True)
    q.set_defaults(func=fit)
    q = sub.add_parser("verify", help="Verify prepared data")
    q.add_argument("--data-dir", type=Path, required=True)
    q.set_defaults(func=lambda a: print(json.dumps(verify_data(a.data_dir), ensure_ascii=False)))
    q = sub.add_parser("validate-inputs", help="Check hidden values, future leakage, placeholders, permutations and labels")
    q.add_argument("--data-dir", type=Path, required=True)
    q.add_argument("--scaler-file", type=Path, required=True)
    q.add_argument("--output-dir", type=Path, required=True)
    q.add_argument("--windows-per-vehicle", type=int, default=3)
    q.set_defaults(func=validate_inputs)
    return p


def main() -> None:
    args = parser().parse_args()
    if args.command == "inspect" and args.excel_header_row <= 0: raise ValueError("header row must be positive")
    if args.command == "validate-inputs" and args.windows_per_vehicle <= 0: raise ValueError("validation windows per vehicle must be positive")
    if args.command == "prepare":
        if args.sheet_name is not None and args.excel_layout == "vehicle-sheets": raise ValueError("--sheet-name cannot be combined with three-sheet mode")
        if args.excel_header_row <= 0: raise ValueError("header row must be positive")
        if args.carry_seconds < 0 or args.episode_gap_seconds <= 0 or args.future_tolerance_seconds < 0:
            raise ValueError("invalid time threshold")
        for name in ("input_seconds", "horizons"):
            if any(x <= 0 or x % args.grid_seconds for x in getattr(args, name)): raise ValueError("input and forecast horizons must be positive grid multiples")
        if args.stride_seconds <= 0 or args.stride_seconds % args.grid_seconds: raise ValueError("stride must align with the grid")
        for name in ("min_observed_fraction", "min_cell_fraction", "min_future_fraction"):
            if not 0 < getattr(args, name) <= 1: raise ValueError("coverage threshold must be in (0, 1]")
    args.func(args)


if __name__ == "__main__":
    try: main()
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"Preprocessing stopped. {exc}", file=sys.stderr)
        sys.exit(2)
