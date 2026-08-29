import argparse

from .catalog import get_algorithm, list_algorithms


def main() -> None:
    parser = argparse.ArgumentParser(description="Browse the CUG RL Lib MARL catalogue")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="list and filter algorithms")
    listing.add_argument("--family")
    listing.add_argument("--training")
    listing.add_argument("--action-space", choices=("discrete", "continuous"))
    detail = sub.add_parser("show", help="show one algorithm")
    detail.add_argument("key")
    args = parser.parse_args()

    if args.command == "show":
        item = get_algorithm(args.key)
        for field, value in vars(item).items():
            print(f"{field}: {', '.join(value) if isinstance(value, tuple) else value}")
        return
    items = list_algorithms(family=args.family, training=args.training,
                            action_space=args.action_space)
    print(f"{'KEY':<20} {'FAMILY':<22} {'TRAINING':<13} NAME")
    for item in items:
        print(f"{item.key:<20} {item.family:<22} {item.training:<13} {item.name}")


if __name__ == "__main__":
    main()
