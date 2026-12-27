"""Run one before/after pair locally. Hosted Sentry requires explicit consent."""

import argparse
import getpass
import logging
import os
import re
import sys
import warnings

import sentry_sdk

from agent import load_examples, run
from model import Flan
from tracing import init, scrub


# Sentry Python SDK 3.1 uses data_collection for these privacy settings.
COLLECTION = dict(
    user_info=False,
    http_bodies=[],
    cookies={"mode": "off"},
    url_query_params={"mode": "off"},
    frame_context_lines=0,
    gen_ai={"inputs": False, "outputs": False},
    mcp={"inputs": False, "outputs": False},
    database_query_data=False,
)


def project(dsn):
    """Accept a hosted HTTPS project only. Never display the ingestion key."""
    match = re.fullmatch(
        r"https://[A-Za-z0-9]+@(o[0-9]+\.ingest(?:\.[a-z0-9-]+)?\.sentry\.io)"
        r"(?::443)?/([0-9]+)",
        dsn,
    )
    if not match:
        raise ValueError("Unsupported destination")
    return "/".join(match.groups())


def confirm_destination():
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise SystemExit("Use a private interactive terminal.")
    with warnings.catch_warnings():
        # Fail closed if the system cannot provide an input prompt without echo.
        warnings.simplefilter("error", getpass.GetPassWarning)
        dsn = getpass.getpass("Hosted Sentry project DSN (hidden) ").strip()
    try:
        destination = project(dsn)
    except ValueError:
        raise SystemExit("Use an HTTPS Sentry-hosted project DSN without a password.") from None
    print("Destination", destination)
    print("Two traces from local inference on the bundled public Maldon example.")
    print("Sentry receives timing, span IDs, model and tool names, usage, decision")
    print("labels, counts, SDK metadata and your network IP. Review your quota.")
    print("The spans omit raw prompts, model output text and tender documents.")
    if input("Type SEND to send the pair or press Enter to stop. ") != "SEND":
        return None
    return dsn


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--hosted", action="store_true",
        help="Prompt for a hosted Sentry destination and require explicit confirmation.",
    )
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        parser.error("Only --hosted is supported. Never pass credentials on the command line.")

    os.environ.pop("SENTRY_PRINT_ENVELOPES", None)
    logging.getLogger("sentry_sdk").setLevel(logging.CRITICAL)
    previous, current = list(load_examples())[5]
    if current["day"] != "2026-12-24" or not previous:
        raise RuntimeError("Unexpected sample")
    model = Flan()  # Verify all local model files before prompting.

    if args.hosted:
        dsn = confirm_destination()
        if dsn is None:
            print("Stopped before connecting.")
            return
        sentry_sdk.init(
            dsn=dsn,
            traces_sample_rate=1.0,
            auto_session_tracking=False,
            default_integrations=False,
            auto_enabling_integrations=False,
            send_client_reports=False,
            environment="public-demo",
            release="tender-review@1.0",
            server_name="local",
            data_collection=COLLECTION,
            debug=False,
            spotlight=False,
            before_send_span=scrub,
            before_send=lambda event, hint: None,
        )
    else:
        sink = init()

    for variant in ("full", "focused"):
        result = run(model, previous, current, variant)
        print(variant, "| answer", result["answer"], "| action", result["action"],
              "| version", result["version"])

    if args.hosted:
        sentry_sdk.flush(timeout=12)
        print("Check the Sentry project for both traces. A local flush cannot prove receipt.")
    else:
        captured = sink.drain()
        if [len(row) for row in captured] != [3, 6]:
            raise RuntimeError("Unexpected span counts")
        print("Verified two local traces with 3 and 6 spans. No upload.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("Cancelled.")
    except Exception as err:
        print(type(err).__name__ + ". Check model files, dependencies and project settings.")
        sys.exit(1)
