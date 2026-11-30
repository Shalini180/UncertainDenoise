"""Shared argument parsing: --config files merged in order, --set key=value overrides."""

import argparse

from udenoise.config import load_config


def parser(doc: str, configs=("configs/base.yaml",)) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", nargs="+", default=list(configs))
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    return p


def load(args) -> dict:
    return load_config(*args.config, overrides=args.set)
