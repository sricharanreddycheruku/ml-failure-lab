import argparse
import csv
import json
import sys
from pathlib import Path

from ml_failure_lab.prediction_check import check_predictions
from ml_failure_lab.registry import CASES
from ml_failure_lab.split_check import check_split


def main(argv: list[str] | None = None) -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Run and inspect small ML evaluation failures.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List runnable cases")
    split_parser = commands.add_parser("check-split", help="Inspect your train/test CSV files")
    split_parser.add_argument("train", type=Path)
    split_parser.add_argument("test", type=Path)
    split_parser.add_argument("--id-column", required=True)
    split_parser.add_argument(
        "--features", nargs="+", default=[], help="Compare columns and show up to five shared rows"
    )
    split_parser.add_argument("--require-new-ids", action="store_true")
    split_parser.add_argument(
        "--group-columns",
        nargs="+",
        action="extend",
        metavar="NAME",
        help="Check each group column for values shared between train and test",
    )
    split_parser.add_argument(
        "--require-new-groups",
        action="store_true",
        help="Fail on any shared group value (needs --group-columns)",
    )
    split_parser.add_argument(
        "--all-features",
        action="store_true",
        help="Compare every column except the declared ID, group, label and time columns",
    )
    split_parser.add_argument(
        "--require-new-features",
        action="store_true",
        help="Fail when selected feature rows overlap (needs --features or --all-features)",
    )
    split_parser.add_argument(
        "--time-column",
        help="Timestamp column where training rows must be earlier than test rows",
    )
    split_parser.add_argument(
        "--min-gap-days",
        type=float,
        help="Require at least this many days between training and test (needs --time-column)",
    )
    split_parser.add_argument(
        "--label-column",
        help="Class label column to compare across training and test splits",
    )
    split_parser.add_argument(
        "--require-all-classes",
        action="store_true",
        help="Fail when any class is missing from either split (needs --label-column)",
    )
    split_parser.add_argument(
        "--normalize-features",
        action="store_true",
        help="Match feature rows by normalized text and equivalent finite numeric values",
    )
    split_parser.add_argument(
        "--round-decimals",
        type=int,
        default=None,
        help="Round numeric feature values half-even to N decimals (needs --normalize-features)",
    )
    split_parser.add_argument(
        "--no-examples",
        action="store_true",
        help="Omit shared ID, near-match ID, group and feature-row examples from the report",
    )
    split_parser.add_argument(
        "--delimiter", default=",", help="One-character field separator, or tab"
    )
    split_parser.add_argument("--json", action="store_true")
    prediction_parser = commands.add_parser(
        "check-predictions", help="Match a predictions CSV to test rows by ID"
    )
    prediction_parser.add_argument("test", type=Path)
    prediction_parser.add_argument("predictions", type=Path)
    prediction_parser.add_argument("--id-column", required=True)
    prediction_parser.add_argument("--prediction-column", required=True)
    prediction_parser.add_argument(
        "--label-column",
        help="Column holding the true label in both files; report rows whose labels differ",
    )
    prediction_parser.add_argument(
        "--no-examples",
        action="store_true",
        help="Omit missing, extra and repeated ID examples from the report",
    )
    prediction_parser.add_argument(
        "--delimiter", default=",", help="One-character field separator, or tab"
    )
    prediction_parser.add_argument("--json", action="store_true")
    run_parser = commands.add_parser("run", help="Compare the incorrect and corrected approaches")
    run_parser.add_argument("case", choices=CASES)
    run_parser.add_argument("--json", action="store_true", help="Print structured measurements")
    verify_parser = commands.add_parser("verify", help="Check a case's declared requirement")
    verify_parser.add_argument("case", choices=CASES)
    verify_parser.add_argument("--approach", choices=["bad", "fixed"], required=True)
    verify_parser.add_argument(
        "--json", action="store_true", help="Print a structured check result"
    )
    args = parser.parse_args(argv)
    if args.command == "check-predictions":
        try:
            result = check_predictions(
                args.test,
                args.predictions,
                args.id_column,
                args.prediction_column,
                label_column=args.label_column,
                no_examples=args.no_examples,
                delimiter="\t" if args.delimiter == "tab" else args.delimiter,
            )
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            parser.exit(2, f"Invalid input: {error}\n")
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Test rows: {result['test_rows']}")
            print(f"Prediction rows: {result['prediction_rows']}")
            print(f"Coverage: {result['coverage']:.1%}")
            missing = result["missing_predictions"]
            print(f"Missing predictions: {missing['count']}")
            if missing["examples"]:
                print(f"  Examples: {', '.join(missing['examples'])}")
            extra = result["extra_predictions"]
            print(f"Extra predictions: {extra['count']}")
            if extra["examples"]:
                print(f"  Examples: {', '.join(extra['examples'])}")
            repeated = result["repeated_predictions"]
            print(f"Repeated predictions: {repeated['count']}")
            if repeated["examples"]:
                print(f"  Examples: {', '.join(repeated['examples'])}")
            mismatches = result["label_mismatches"]
            if mismatches is not None:
                print(f"Label mismatches: {mismatches['count']}")
                if mismatches["examples"]:
                    print(f"  Examples: {', '.join(mismatches['examples'])}")
        mismatch_count = (result["label_mismatches"] or {"count": 0})["count"]
        if (
            mismatch_count == 0
            and result["missing_predictions"]["count"] == 0
            and result["extra_predictions"]["count"] == 0
            and result["repeated_predictions"]["count"] == 0
        ):
            return 0
        return 1
    if args.command == "check-split":
        try:
            result = check_split(
                args.train,
                args.test,
                args.id_column,
                args.features,
                args.require_new_ids,
                args.time_column,
                label_column=args.label_column,
                normalize_features=args.normalize_features,
                round_decimals=args.round_decimals,
                require_all_classes=args.require_all_classes,
                require_new_features=args.require_new_features,
                group_columns=args.group_columns,
                require_new_groups=args.require_new_groups,
                no_examples=args.no_examples,
                delimiter="\t" if args.delimiter == "tab" else args.delimiter,
                all_features=args.all_features,
                min_gap_days=args.min_gap_days,
            )
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            parser.exit(2, f"Invalid split input: {error}\n")
        time_order = result["time_order"]
        if time_order is not None:
            without = time_order["values_without_offset"]
            without_total = without["train"] + without["test"]
            rows_total = result["train_rows"] + result["test_rows"]
            if 0 < without_total < rows_total:
                print(
                    f"Warning: {without['train']} training and {without['test']} test time values "
                    "have no UTC offset and were read as UTC, while others have one.",
                    file=sys.stderr,
                )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"{result['status']}: {result['requirement']}")
            print(f"Shared IDs: {result['shared_ids']}")
            near = result["near_match_ids"]
            if near["count"]:
                near_line = f"Near match IDs (case or space only): {near['count']}"
                if near["examples"] is not None:
                    near_line += f" {json.dumps(near['examples'])}"
                print(near_line)
            if result["shared_id_examples"]:
                print(f"Example shared IDs: {', '.join(result['shared_id_examples'])}")
            print(
                f"Test rows with shared IDs: {result['affected_test_rows']} "
                f"({result['affected_test_fraction']:.1%})"
            )
            for column, group in (result["group_overlap"] or {}).items():
                print(
                    f"{column}: {group['shared_values']} shared values, "
                    f"{group['affected_test_rows']} affected test rows"
                )
            overlap = result["exact_feature_overlap"]
            if overlap is not None:
                if args.round_decimals is not None:
                    feature_label = (
                        "Exact shared feature rows "
                        f"(normalized, rounded to {args.round_decimals} decimals)"
                    )
                elif args.normalize_features:
                    feature_label = "Exact shared feature rows (normalized)"
                else:
                    feature_label = "Exact shared feature rows"
                print(f"{feature_label}: {overlap['distinct_shared_rows']}")
                if overlap["conflicting_label_rows"] is not None:
                    print(
                        "Shared feature rows with conflicting labels: "
                        f"{overlap['conflicting_label_rows']}"
                    )
                print(
                    f"Test rows with matching features: {overlap['affected_test_rows']} "
                    f"({overlap['affected_test_fraction']:.1%})"
                )
                if overlap["examples"]:
                    print(f"Example shared feature rows: {json.dumps(overlap['examples'])}")
            if time_order is not None:
                print(f"Earliest training time: {time_order['earliest_train']}")
                print(f"Latest training time: {time_order['latest_train']}")
                print(f"Earliest test time: {time_order['earliest_test']}")
                print(f"Latest test time: {time_order['latest_test']}")
                if time_order["min_gap_days"] is not None:
                    print(
                        f"Time gap: {time_order['gap_seconds']} seconds "
                        f"(minimum {time_order['min_gap_days']} days)"
                    )
                if time_order["overlapping"]:
                    print("Time order: training rows are not all earlier than test rows")
                    print(
                        "Test rows at or before the latest training time: "
                        f"{time_order['affected_test_rows']} "
                        f"({time_order['affected_test_fraction']:.1%})"
                    )
            labels = result.get("label_distribution")
            if labels is not None:
                print(f"Label column: {labels['column']}")
                for split_name, fractions_name in (
                    ("train_counts", "train_fractions"),
                    ("test_counts", "test_fractions"),
                ):
                    heading = "Training" if split_name == "train_counts" else "Test"
                    print(f"{heading} class counts:")
                    for label, count in labels[split_name].items():
                        fraction = labels[fractions_name][label]
                        name = json.dumps(label, ensure_ascii=False)
                        print(f"  {name}: {count} ({fraction:.1%})")
                print(
                    "Classes missing from test: "
                    + json.dumps(labels["missing_in_test"], ensure_ascii=False)
                )
                print(
                    "Classes missing from training: "
                    + json.dumps(labels["missing_in_train"], ensure_ascii=False)
                )
            if copies := result["label_copy_columns"]:
                print(f"Warning: possible label copies in {json.dumps(copies, ensure_ascii=False)}")
            print(result["limitation"])
        return int(result["status"] == "FAIL")
    if args.command == "list":
        for name in CASES:
            print(name)
        return 0
    case = CASES[args.case]
    if args.command == "verify":
        status = "PASS"
        reason = args.case + " meets its declared requirement."
        try:
            case.verify(args.approach)
        except ValueError as error:
            status = "FAIL"
            reason = str(error)
        if args.json:
            print(
                json.dumps(
                    {
                        "case": args.case,
                        "approach": args.approach,
                        "status": status,
                        "reason": reason,
                    },
                    indent=2,
                )
            )
        else:
            print(f"{status}: {reason}")
        return int(status == "FAIL")
    result = case.run()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["question"])
        print()
        for row in result["measurements"]:
            print(" | ".join(f"{key}={value}" for key, value in row.items()))
        print("\nRequirement: " + result["requirement"])
        print(result["interpretation"])
        print("\nLimit: " + result["limitation"])
    return 0
