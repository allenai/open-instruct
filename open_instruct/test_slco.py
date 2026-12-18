import json
import subprocess
import sys

import pytest

from open_instruct.slco import PublicTransition, RepeatedTransitionRule, SLCOController


def unavailable(rule_item):
    return rule_item.observation == {"status": "retryable"}


def test_non_kwa_rule_agrees_in_active_and_shadow_modes():
    rule = RepeatedTransitionRule(eligible=unavailable, window=2, first_turn=3, turn_limit=5)
    active = SLCOController(rule, mode="active")
    shadow = SLCOController(rule)
    observations = [
        PublicTransition({"operation": "lookup", "request_id": str(i)}, {"status": "retryable"})
        for i in range(4)
    ]
    assert [active.observe(turn, done=False) for turn in observations[:3]] == [False, False, True]
    assert not any(shadow.observe(turn, done=i == 3) for i, turn in enumerate(observations))
    assert shadow.first_stop == active.first_stop == 3


@pytest.mark.parametrize("final", [False, True])
def test_non_kwa_rule_never_overrides_native_completion_or_productive_observations(final):
    rule = RepeatedTransitionRule(eligible=unavailable, window=2, first_turn=2)
    controller = SLCOController(rule, mode="active")
    assert not controller.observe(PublicTransition("lookup", {"status": "retryable"}), done=False)
    response = {"status": "retryable" if final else "found"}
    assert not controller.observe(PublicTransition("lookup", response), done=final)
    assert controller.first_stop is None


def test_public_jsonl_replay_runs_without_site_packages():
    turns = [{"action": "lookup", "observation": "busy", "done": i == 3} for i in range(4)]
    result = subprocess.run(
        [sys.executable, "-S", "-m", "scripts.research.slco_replay", "-",
         "--eligible-observation-json", '"busy"', "--window", "2", "--first-turn", "2"],
        input=json.dumps({"id": "example", "turns": turns}), capture_output=True, text=True, check=True,
    )
    assert json.loads(result.stdout) == {"id": "example", "turns": 4, "first_stop": 2,
                                        "recorded_turns_after_stop": 2}
