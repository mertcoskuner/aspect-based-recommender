"""Entry point: run the review-mining pipeline or regenerate the sweep figures."""

from analyze import run_analysis
from args import args_parser
from pipeline import run_pipeline


def main() -> None:
    """Run the selected mode."""
    args = args_parser()
    if args.mode == "analyze":
        run_analysis(args)
        return
    run_pipeline(args)


if __name__ == "__main__":
    main()
