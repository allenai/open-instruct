"""Run SLCO in shadow mode on public action/observation JSONL traces."""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from open_instruct.slco import PublicTransition, RepeatedTransitionRule, SLCOController


def replay_episode(episode, rule):
    controller = SLCOController(rule, mode="shadow")
    turns = episode["turns"]
    for turn in turns:
        if type(turn["done"]) is not bool:
            raise ValueError("Each turn must have a boolean done field")
        controller.observe(PublicTransition(turn["action"], turn["observation"]), done=turn["done"])
    return {
        "id": episode.get("id"),
        "turns": len(turns),
        "first_stop": controller.first_stop,
        "recorded_turns_after_stop": len(turns) - controller.first_stop if controller.first_stop is not None else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSONL file or - for standard input")
    parser.add_argument("--eligible-observation-json", required=True, type=json.loads)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--first-turn", type=int, default=4)
    parser.add_argument("--turn-limit", type=int, help="Exclusive turn limit")
    args = parser.parse_args()
    rule = RepeatedTransitionRule(
        eligible=lambda item: item.observation == args.eligible_observation_json,
        window=args.window,
        first_turn=args.first_turn,
        turn_limit=args.turn_limit,
    )
    with (nullcontext(sys.stdin) if args.input == "-" else Path(args.input).open()) as lines:
        for line in lines:
            if line.strip():
                print(json.dumps(replay_episode(json.loads(line), rule)))


if __name__ == "__main__":
    main()
