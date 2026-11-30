"""Create one background-evaluation experiment in an isolated Beaker API process.
The coordinator invokes this worker with a rendered specification and a deadline,
so an unresponsive submission cannot block training indefinitely. It returns the
experiment ID on success or a bounded diagnostic with environment credentials
redacted on failure; its own alarm remains active if the caller exits.
"""

import json
import os
import random
import re
import signal
import sys
import time

from beaker import Beaker
from beaker.exceptions import BeakerExperimentConflict, BeakerNotFoundError

CONFLICT_MAX_ATTEMPTS = 4
CONFLICT_BASE_BACKOFF = 0.5


def diagnostic(error):
    """Keep useful API errors without persisting credentials echoed by dependencies."""
    message = str(error)
    for name, value in os.environ.items():
        if value and any(part in name.upper() for part in ("TOKEN", "KEY", "SECRET", "PASSWORD")):
            message = message.replace(value, "[REDACTED]")
    message = re.sub(r"(?i)Bearer\s+\S+", "Bearer [REDACTED]", message)
    return {"error": type(error).__name__, "message": message[:2000]}


def create_experiment(client, path, name):
    """Create a named experiment, retrying only verified transient workspace 409s.

    Beaker returns HTTP 409 on concurrent workspace write contention and beaker-py
    unconditionally maps 409 to BeakerExperimentConflict(name). Before retrying,
    verify that ``{user}/{name}`` does not exist so real duplicate-name conflicts
    still fail immediately without duplicate submission.
    """
    for attempt in range(CONFLICT_MAX_ATTEMPTS):
        try:
            return client.experiment.create(spec=path, name=name)
        except BeakerExperimentConflict:
            if attempt + 1 >= CONFLICT_MAX_ATTEMPTS:
                raise
            try:
                client.workload.get(f"{client.user_name}/{name}")
            except BeakerNotFoundError:
                time.sleep(CONFLICT_BASE_BACKOFF * (2**attempt) + random.uniform(0, 0.25))
                continue
            raise


def main():
    path, workspace, name, deadline = sys.argv[1:]
    # The deadline survives trainer exit (the daemon caller may disappear first).
    signal.alarm(int(deadline))
    try:
        with Beaker.from_env(default_workspace=workspace, check_for_upgrades=False) as client:
            experiment = create_experiment(client, path, name)
            print(json.dumps({"id": experiment.experiment.id}))
    except Exception as error:
        print(json.dumps(diagnostic(error)), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
