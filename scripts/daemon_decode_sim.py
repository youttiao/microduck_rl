#!/usr/bin/env python3
"""What the microduck daemon would make of a manifest.json — before it reaches a robot.

The logic lives in `mjlab_microduck.publish.daemon_decode`, so the publisher can gate on the
same rules; this is the command line over it.

    python scripts/daemon_decode_sim.py publish-<name>/manifest.json
    python scripts/daemon_decode_sim.py manifest.json --repo youttiao/microduck-cmu43-walk
    python scripts/daemon_decode_sim.py manifest.json --strict

Exit codes:

    0  the daemon would take it, and every field would be read the way it was written
    1  it would be refused, discarded, or misread — the manifest is not safe to publish
    2  the file could not be read

`--strict` turns the warnings into failures as well. Without it a manifest the daemon
accepts but reads differently (a prose `entry_pose`, a slot it does not know) still exits 0,
because that is what the daemon does with it. `uv run publish` checks in strict mode, so
nothing like that can reach a repo.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mjlab_microduck.publish import daemon_decode as dd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path, help="the manifest.json to check")
    parser.add_argument("--repo", default=None, help="the Hub repo id, e.g. youttiao/microduck-foo")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail on warnings too, not only on what the daemon refuses",
    )
    args = parser.parse_args(argv)

    try:
        data = json.loads(args.manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"error: cannot read {args.manifest}: {e}", file=sys.stderr)
        return 2

    result = dd.check_manifest(data, args.repo, strict=args.strict)
    print(dd.format_report(result, args.manifest), end="")

    if args.strict:
        problems = result.problems()
        if problems:
            print("   strict: this manifest would not reach a repo:")
            for problem in problems:
                print(f"     - {problem}")
            return 1
        return 0
    if result.discarded or result.rejections or not result.assertions_ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
