# Issue tracker: GitHub

Use the `gh` CLI for issues once an Equalizer GitHub remote is configured.
Until then, keep issue work local.

## Conventions

- **Create an issue**: `gh issue create --title "..." --body "..."`
- **Read an issue**: `gh issue view <number> --comments`
- **List issues**: `gh issue list --state open`
- **Comment on an issue**: `gh issue comment <number> --body "..."`
- **Apply or remove labels**: `gh issue edit <number> --add-label "..."` / `--remove-label "..."`
- **Close**: `gh issue close <number> --comment "..."`

Use the Equalizer remote as the issue tracker, not the Portviz upstream.

## Pull requests as a triage surface

**PRs as a request surface: no.** Triage applies to issues, not external pull requests.

## When a skill says "publish to the issue tracker"

Create a GitHub issue.

## When a skill says "fetch the relevant ticket"

Run `gh issue view <number> --comments`.
