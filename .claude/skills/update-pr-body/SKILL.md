---
name: update-pr-body
description: Edit a GitHub pull request description, including test results and Beaker runs.
allowed-tools: Bash(gh:*)
---

Use the GitHub REST API for PR body edits. It also works with CLI versions affected by the Projects (classic) GraphQL error.

1. Use the requested PR number, or find the PR for the current branch with `gh pr view --json number,url`.
2. Read the existing body with `gh api 'repos/{owner}/{repo}/pulls/<number>' --jq '.body // ""'`. Preserve existing sections and apply the requested change to the full text. For experiment results, follow the Runs format in `AGENTS.md`.
3. Save the edited text to a temporary file, then submit it from the target repository:

   ```sh
   gh api --method PATCH 'repos/{owner}/{repo}/pulls/<number>' -F 'body=@/path/to/edited-body.md' --jq .html_url
   ```
