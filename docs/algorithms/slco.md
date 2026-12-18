# SLCO for tool-using rollouts

SLCO is an opt-in stopping method for training-time rollouts. After each tool action and its public response, it can stop the rollout before another action is sampled. The environment supplies the outcome for the stopped trajectory, and the existing learner trains on the actions that were actually sampled. The method can be used with an outcome-based learner such as GRPO when its rollout loop exposes completed tool transitions and handles early termination. The library API is available today. Core GRPO, DeepSpeed GRPO, and MILES launch configs do not expose an SLCO switch.

The implementation in `open_instruct.slco` uses only the Python standard library. It accepts public action and observation values, typically JSON-compatible objects. It has no KWA, Modal, model, or GPU dependency.

## Configure a rule and connect it to a rollout

The built-in rule requires a window of equivalent public transitions that all satisfy an eligibility function supplied by the environment adapter. Use the eligibility function to select a failure or no-progress signal that has a clear meaning for your tools. Repetition alone can be productive. The rule ignores volatile receipt and request IDs in its signature. Supply an `action_key` if the environment needs stricter comparison of arguments. `first_turn` is one-based, and the optional `turn_limit` is exclusive.

```python
from open_instruct.slco import PublicTransition, RepeatedTransitionRule, SLCOController

rule = RepeatedTransitionRule(
    eligible=lambda transition: transition.observation == {"status": "unavailable"},
    window=4,
    first_turn=4,
    turn_limit=12,
)
controller = SLCOController(rule, mode="shadow")  # Create a new controller per rollout.

# Call after executing a tool and recording the action and public response.
should_stop = controller.observe(
    PublicTransition(action={"tool": "lookup", "query": "example"}, observation={"status": "unavailable"}),
    done=False,
)
```

In shadow mode `observe` records the first proposed stop in `first_stop` and lets the rollout continue. In active mode, break before requesting the next action when `observe` returns true. Pass the stopped trajectory to your environment's ordinary unfinished-outcome path. Preserve sampled actions, masks, and log probabilities, and use the same reward and update code in both arms. When the environment has already finished, pass `done=True` so SLCO leaves its terminal outcome intact. For a standard baseline without instrumentation, omit the controller.

Start in shadow mode and inspect later successful continuations after proposed stops before switching to active mode. Compare the arms under a predeclared compute budget and use the same held-out tasks without the controller. The included method does not terminate on regression.

## Run a CPU replay on your own traces

From the repository root, provide one JSON object per line with `turns` containing the public `action`, `observation`, and boolean `done` for each step. `id` is optional. For example:

```bash
python3 -m scripts.research.slco_replay - \
  --eligible-observation-json '"busy"' --window 2 --first-turn 2 <<'JSONL'
{"id":"demo","turns":[{"action":{"tool":"lookup"},"observation":"busy","done":false},{"action":{"tool":"lookup"},"observation":"busy","done":false},{"action":{"tool":"lookup"},"observation":"finished","done":true}]}
JSONL
```

This reports `first_stop: 2` and one recorded turn after that boundary. Substitute a trace file for `-` to replay multiple episodes. The suffix count describes the recorded trace. It cannot measure the outcome of an actively shortened rollout.

## Pilot evidence

A separate KWA research pilot tested the method on one pinned model, one paired training seed, and 32 disjoint held-out tasks. Its eligibility rule required four identical unavailable calculations. Both arms used the same outcome-only update, and evaluation ran without the controller.

| Arm | Held-out correct | Measured training time | Training exposures |
| --- | ---: | ---: | ---: |
| Standard G=1 | 5/32 | 552.423 s | 21 |
| SLCO | 8/32 | 561.281 s | 22 |

Both arms got five tasks right, SLCO alone got three right, and both missed 24. The 8.858-second training gap met the predeclared matching rule. This is a single exploratory pilot. The repository's standalone replay tool can test the stopping rule on user-provided traces without the KWA pilot runtime or data. [Completed Modal evaluation](https://modal.com/apps/bettorca-llc/main/ap-wsKSuFNEIQqvZf6cHv4OJj)
