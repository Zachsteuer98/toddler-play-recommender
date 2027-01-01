"""Command-line interface: demo, train, recommend, validate and import-sheet."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from . import __version__
from .io import (
    DATE_ORDERS,
    import_sheet_csv,
    load_activities,
    load_events,
    privacy_warnings,
    save_events,
)
from .models import (
    MODEL_KINDS,
    TARGETS,
    InsufficientDataError,
    ModelCard,
    load_model,
    save_model,
    train_model,
)
from .recommend import RecommendationResult, Recommender, RecommenderConfig
from .schema import (
    ACTIVITY_COLUMNS,
    EVENT_COLUMNS,
    Context,
    RhythmSlot,
    ValidationError,
    Weather,
    parse_timestamp,
)
from .synthetic import synthetic_activities, synthetic_events


def _format_card(card: ModelCard) -> str:
    lines = [
        f"{card.kind} predicting {card.target}: {card.n_events} events "
        f"({card.n_train} past for training, {card.n_test} later for testing)",
        f"  {'':24}{'holdout MAE':>12}{'Spearman':>10}{'backtest MAE':>14}",
    ]
    for name, metrics in card.holdout.items():
        rho = metrics["spearman"]
        lines.append(
            f"  {name:24}{metrics['mae']:>12.3f}{'n/a' if rho is None else f'{rho:.2f}':>10}"
            f"{card.backtest_mae[name]:>14.3f}"
        )
    verdict = (
        "yes" if card.promoted else "no, it does not beat the baselines, so it will be ignored"
    )
    lines.append(f"  promoted: {verdict}")
    return "\n".join(lines)


def _format_result(result: RecommendationResult) -> str:
    if not result.recommendations:
        return "  No activity passes the rules for this context. Try more time or another slot."
    lines: list[str] = []
    for rec in result.recommendations:
        tag = "  [exploring]" if rec.is_exploration else ""
        lines.append(f"  {rec.rank}. {rec.name}  (score {rec.score:.2f}){tag}")
        lines.append(f"     why: {'; '.join(rec.reasons)}")
        if rec.cautions:
            lines.append(f"     note: {'; '.join(rec.cautions)}")
    return "\n".join(lines)


def _result_dict(result: RecommendationResult) -> dict[str, object]:
    return {
        "strategy": result.strategy,
        "n_events": result.n_events,
        "recommendations": [rec.to_dict() for rec in result.recommendations],
        "excluded": {key: list(reasons) for key, reasons in result.excluded.items()},
    }


def _demo(args: argparse.Namespace) -> int:
    activities, events = synthetic_activities(), synthetic_events()
    context = Context(
        timestamp=datetime(2025, 7, 21, 10),
        child_age_months=30,
        weather=Weather.CLOUDY,
        child_energy=4,
        parent_energy=3,
        available_minutes=45,
    )
    config = RecommenderConfig(seed=args.seed)
    print("All data in this demo is synthetic.\n")
    print("Cold start (no events: rules and exploration only)")
    print(_format_result(Recommender(activities, config=config).recommend(context)))
    print("\nTraining with temporal validation")
    model = train_model(events, activities, seed=args.seed)
    print(_format_card(model.card))
    print("\nDaily rhythm from the full log")
    plan = Recommender(activities, events, model=model, config=config).daily_plan(context)
    for slot, result in plan.items():
        print(f"{slot.value}  [{result.strategy}]")
        print(_format_result(result))
    return 0


def _train(args: argparse.Namespace) -> int:
    activities = load_activities(args.activities)
    events = load_events(args.events, activities)
    model = train_model(
        events,
        activities,
        kind=args.kind,
        target=args.target,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    card_path = save_model(model, args.model_out)
    print(_format_card(model.card))
    if args.show_rules:
        print(model.rules_text() or "Only decision trees have readable rules.")
    print(f"Saved {args.model_out} and {card_path}")
    return 0


def _recommend(args: argparse.Namespace) -> int:
    activities = load_activities(args.activities)
    events = load_events(args.events, activities) if args.events else []
    model = load_model(args.model) if args.model else None
    if model is not None and not model.card.promoted:
        print("note: the model did not beat its baselines and is ignored", file=sys.stderr)
    when = parse_timestamp(args.timestamp) if args.timestamp else datetime.now()
    context = Context(
        timestamp=when.replace(microsecond=0),
        child_age_months=args.age_months,
        weather=Weather(args.weather),
        child_energy=args.child_energy,
        parent_energy=args.parent_energy,
        available_minutes=args.minutes,
        slot=RhythmSlot(args.slot),
        child_key=args.child_key,
    )
    recommender = Recommender(
        activities, events, model=model, config=RecommenderConfig(seed=args.seed)
    )
    explore = not args.no_explore
    if args.plan:
        plan = recommender.daily_plan(context, explore=explore)
        if args.json:
            print(json.dumps({slot.value: _result_dict(r) for slot, r in plan.items()}, indent=2))
        else:
            for slot, result in plan.items():
                print(f"{slot.value}\n{_format_result(result)}")
        return 0
    result = recommender.recommend(context, top_k=args.top_k, explore=explore)
    if args.json:
        print(json.dumps(_result_dict(result), indent=2))
    else:
        print(f"strategy: {result.strategy} ({result.n_events} events)\n{_format_result(result)}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    activities = load_activities(args.activities)
    print(f"{args.activities}: {len(activities)} valid activities")
    warnings = [
        f"{args.activities}: {w}" for w in privacy_warnings(args.activities, ACTIVITY_COLUMNS)
    ]
    if args.events:
        events = load_events(args.events, activities)
        print(f"{args.events}: {len(events)} valid events")
        warnings += [f"{args.events}: {w}" for w in privacy_warnings(args.events, EVENT_COLUMNS)]
    for warning in warnings:
        print(f"privacy: {warning}", file=sys.stderr)
    return 1 if warnings else 0


def _import_sheet(args: argparse.Namespace) -> int:
    activities = load_activities(args.activities)
    events, dropped = import_sheet_csv(
        args.input, activities, child_key=args.child_key, date_order=args.date_order
    )
    save_events(events, args.output)
    print(f"Wrote {len(events)} events to {args.output}")
    if dropped:
        print(f"Discarded columns: {', '.join(dropped)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="toddler-play", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="run end to end on synthetic data")
    demo.add_argument("--seed", type=int, default=42)
    demo.set_defaults(run=_demo)

    train = commands.add_parser("train", help="train and validate a model")
    train.add_argument("--activities", type=Path, required=True)
    train.add_argument("--events", type=Path, required=True)
    train.add_argument("--model-out", type=Path, default=Path("artifacts/model.joblib"))
    train.add_argument("--kind", choices=("auto", *MODEL_KINDS), default="auto")
    train.add_argument("--target", choices=TARGETS, default="reward")
    train.add_argument("--test-fraction", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--show-rules", action="store_true", help="print decision-tree rules")
    train.set_defaults(run=_train)

    rec = commands.add_parser("recommend", help="recommend activities for a context")
    rec.add_argument("--activities", type=Path, required=True)
    rec.add_argument("--events", type=Path, help="event log; omit for a cold start")
    rec.add_argument("--model", type=Path, help="trusted model file created by 'train'")
    rec.add_argument("--age-months", type=int, required=True)
    rec.add_argument("--weather", choices=[w.value for w in Weather], default="cloudy")
    rec.add_argument("--child-energy", type=int, default=3, help="1-5")
    rec.add_argument("--parent-energy", type=int, default=3, help="1-5")
    rec.add_argument("--minutes", type=int, default=30, help="minutes available")
    rec.add_argument("--slot", choices=[s.value for s in RhythmSlot], default="any")
    rec.add_argument("--timestamp", help="local ISO 8601 time; defaults to now")
    rec.add_argument("--child-key", default="child-1", help="pseudonym, never a real name")
    rec.add_argument("--top-k", type=int, default=3)
    rec.add_argument("--plan", action="store_true", help="fill all daily rhythm slots")
    rec.add_argument("--no-explore", action="store_true", help="rank by score only")
    rec.add_argument("--json", action="store_true")
    rec.add_argument("--seed", type=int, default=42)
    rec.set_defaults(run=_recommend)

    validate = commands.add_parser("validate", help="check data files and scan for private data")
    validate.add_argument("--activities", type=Path, required=True)
    validate.add_argument("--events", type=Path)
    validate.set_defaults(run=_validate)

    sheet = commands.add_parser("import-sheet", help="convert a spreadsheet CSV export to events")
    sheet.add_argument("--input", type=Path, required=True)
    sheet.add_argument("--activities", type=Path, required=True)
    sheet.add_argument("--output", type=Path, required=True)
    sheet.add_argument("--child-key", default="child-1", help="pseudonym, never a real name")
    sheet.add_argument("--date-order", choices=tuple(DATE_ORDERS), default="mdy")
    sheet.set_defaults(run=_import_sheet)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return an exit code."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.run(args))
    except (ValidationError, InsufficientDataError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
