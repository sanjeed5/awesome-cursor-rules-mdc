---
name: github-actions
description: Write and review secure GitHub Actions workflows. Use when creating or editing files in .github/workflows, adding CI, caching, matrix builds, releases or cloud deploys, pinning actions, or fixing workflow permission and script injection problems.
license: MIT
metadata:
  reviewed: "2026-12-23"
---

# GitHub Actions

## Security rules

1. **Give the token as little as possible.** Set `permissions: {}` for the workflow, then add what each job needs.
2. **Never put untrusted text in `run:`.** `${{ github.event.pull_request.title }}` is pasted into the script before it runs, so a title can run commands. Pass it through `env:` and use `"$TITLE"`. Branch names, issue text and commit messages are untrusted too.
3. **Lock third-party actions.** Tags can be moved to different code. The strongest option is a workflow lockfile, which `gh actions-lock` writes to `.github/workflows/actions.lock`. Never edit it by hand. Without one, pin each action to a full commit SHA with the version in a comment.
4. **Avoid `pull_request_target`.** It has access to secrets, even for pull requests from forks. Never use it, or `workflow_run`, to check out and run code from a fork. `actions/checkout` v7 blocks this by default, so don't set `allow-unsafe-pr-checkout`.
5. **Use OIDC for cloud logins**, not long-lived keys. Give only that job `id-token: write`, and limit the cloud role to your repository and environment.
6. **Set `persist-credentials: false` on checkout** unless a later step pushes with git.
7. **Don't restore a cache in a release job.** Code from another run could have changed it.

Find the current version and SHA of an action when you need it. Don't rely on memory or copy an old one:

```bash
repo=actions/checkout
tag=$(gh api "repos/$repo/releases/latest" --jq .tag_name)
gh api "repos/$repo/commits/$tag" --jq .sha
```

## CI

```yaml
# .github/workflows/ci.yml
name: CI

on:
  pull_request:
  push:
    branches: [main]

permissions: {}

concurrency:
  group: ci-${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' }}

jobs:
  test:
    name: Test on Python ${{ matrix.python }}
    runs-on: ubuntu-24.04
    timeout-minutes: 10
    permissions:
      contents: read
    strategy:
      fail-fast: false
      matrix:
        python: ["3.12", "3.15"]
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951 # v10.4.2
        with:
          python-version: ${{ matrix.python }}
      - run: uv sync --locked
      - run: uv run pytest

  # Make only this job required. Its name stays the same when the matrix changes.
  ci-ok:
    name: CI passed
    if: ${{ always() }}
    needs: [test]
    runs-on: ubuntu-24.04
    timeout-minutes: 2
    permissions: {}
    steps:
      - env:
          RESULT: ${{ needs.test.result }}
        run: test "$RESULT" = "success"
```

## Release

Build in one job and publish in another, so that build scripts never run with publishing rights.

```yaml
# .github/workflows/release.yml
name: Release

on:
  push:
    tags: ["v*"]

permissions: {}

concurrency:
  group: release-${{ github.ref }}
  cancel-in-progress: false

jobs:
  build:
    name: Build
    runs-on: ubuntu-24.04
    timeout-minutes: 10
    permissions:
      contents: read
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951 # v10.4.2
        with:
          enable-cache: false
      - run: uv build
      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2
        with:
          name: dist
          path: dist/
          if-no-files-found: error

  publish:
    name: Publish to PyPI
    needs: build
    runs-on: ubuntu-24.04
    timeout-minutes: 10
    environment: pypi
    permissions:
      id-token: write # PyPI trusted publishing
    steps:
      - uses: actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333 # v8.0.2
        with:
          name: dist
          path: dist/
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951 # v10.4.2
        with:
          enable-cache: false
          ignore-empty-workdir: true
      - run: uv publish --trusted-publishing always
```

## Common mistakes

- **No timeout.** The default is 6 hours. Set `timeout-minutes` on every job.
- **`if: always()` on cleanup or upload steps** also runs after a cancel. Use `if: ${{ !cancelled() }}` when you only want "even if tests failed".
- **Required checks with `paths:` filters.** A skipped workflow never reports, so the pull request waits forever. Filter inside the workflow instead.
- **Pushing with `GITHUB_TOKEN`** doesn't start other push workflows. This is deliberate, to prevent loops.
- **Secrets are empty** on pull requests from forks. Skip steps that need them.
- **`echo "::set-output"` and `::set-env`** no longer work. Write to `"$GITHUB_OUTPUT"` and `"$GITHUB_ENV"`. Never write untrusted text to `GITHUB_ENV`.
- **Pipes hide failures** in the default shell. Set `shell: bash`, which turns on `pipefail`.
- **Two artifacts can't share a name** in one run. Add the matrix value to the name.
- **`needs` jobs are skipped when a dependency fails**, and a skipped job counts as passing for a required check. That's why the CI example above ends with a job that always runs.

## Check your work

Run both tools. `actionlint` finds mistakes and `zizmor` finds security problems.

```bash
actionlint
uvx zizmor .github/workflows
```

Use Dependabot or Renovate to update pinned SHAs. Dependabot doesn't send security alerts for actions pinned by SHA, so keep version updates on.
