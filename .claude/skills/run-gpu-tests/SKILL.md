---
name: run-gpu-tests
description: Run the GPU test suite on Beaker and add its GPU_TESTS line to the PR body. Use when asked to run the GPU tests.
---

Please launch the GPU tests manually on Beaker with:

./scripts/train/build_image_and_launch.sh scripts/test/run_gpu_pytest.sh

Monitor the experiment with the `monitor-experiment` skill. After the tests pass, read the current
pull request description, preserve it, and add the following line at the end:

```text
GPU_TESTS=[EXPERIMENT_ID](https://beaker.org/ex/EXPERIMENT_ID)
```

If `gh pr edit` fails with the Projects (classic) error, save the full edited description to a
temporary file outside the checkout. Use the repository and number from the pull request URL and
substitute your temporary file path:

```sh
gh api --method PATCH 'repos/{owner}/{repo}/pulls/<number>' -F 'body=@/path/to/edited-body.md'
```
