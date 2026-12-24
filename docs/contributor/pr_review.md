# Pull request review

Adapted from `chap-core/docs/contributor/pr_review.md`, keeping only what applies to
chap-llm. Most PRs here are written with AI coding agents, so review is a short,
focused human pass rather than a line-by-line read.

## What review is for

Review exists to keep four things out of `main`, in this order:

1. Malicious or unsafe code: injection, unsafe deserialisation, leaked secrets,
   unsafe file or subprocess handling.
2. Critical bugs that would reach production, especially edge cases the tests do
   not cover.
3. Surprising agent decisions that nobody has looked at: silently swallowed errors,
   disabled or weakened tests, scope well beyond the PR title, or a roundabout
   solution where a simple one exists.
4. Code that will be hard to maintain.

Review is not for polish. Style preferences are not worth a review round trip.

## Asking for review

The PR template has a `Review needed` line. The author fills in one of three values,
and the reviewer adjusts effort accordingly:

- `quick-merge`: the author is confident. The reviewer skims the diff, fixes small
  things directly, and merges.
- `check: <what>`: the author is unsure about one specific thing. The reviewer looks
  at that thing properly and skims the rest.
- `full`: the author wants a thorough review, either because the change is risky or
  because they want to learn from it. The reviewer reads everything and explains
  findings.

If a PR sits for more than a couple of days, the author asks in Slack and says which
of the three they need.

## Fixing things directly

Reviewers may push small fixes to the author's branch instead of requesting changes.
This covers formatting, naming, typos, docstrings, test cleanups, and similar changes
that do not alter behaviour. Leave a one-line comment on the PR saying what was
changed.

Anything that changes behaviour, public interfaces, or the approach goes back to the
author as a comment, so they can decide and learn from it.

## Redundant tests

Agents tend to add more tests than a change needs. A test is redundant when it
duplicates an existing test, exercises the same code path several times with trivially
different inputs, or tests framework behaviour rather than this repository's code.
Point at the overlapping existing test and remove, or ask to remove, the redundant
one. Fewer, sharper tests are easier to keep green.

## Reviewing with an agent

Asking Claude to review a PR in this repository picks up the `pr-review` skill
(`.claude/skills/pr-review/SKILL.md`), or invoke it with `/pr-review <number>`. It reads
the `Review needed` line, runs `/code-review` at matching depth (`quick-merge` low,
`check` medium, `full` high), checks the repository conventions, and reports with one
line per finding and a verdict: safe to merge, needs a look, or do not merge. Ask for
high effort explicitly when you want an occasional deep pass.

On GitHub, the `Claude PR review` workflow (`.github/workflows/claude-pr-review.yml`)
reviews every non-draft PR when it is opened, with inline comments and a short summary.
New pushes do not trigger it, to keep token use down: comment `@claude review` on the PR
to get a fresh review.

## Reviewing the reply check

The reply check (`chap_llm/check/`) reads text the LLM wrote, using patterns. A new
wording can always break a pattern, so a review can always find one more. To keep
review rounds finite, findings in the check are sorted by what they cause:

- **A wrong reply passes the check** (a reversed direction, an invented driver, a wrong
  number). This is a bug: fix it before merging, as with any critical bug. If a pattern
  cannot catch it, add it to the `KNOWN_GAPS` table in the step's tests.
- **A correct reply is rejected** (a wording the patterns misread). This does not block
  a merge. Add the sentence to the `KNOWN_FALSE_FAILURES` table in the step's tests
  (strict xfail) and name it in the step's docstring. The eval run on real replies
  decides which ones are worth fixing.

A rejected reply fails safe: it is flagged, and no wrong information reaches the user.
A wrong reply that passes does reach the user. That is why the two weigh differently.

## chap-llm specific checks

These come from `CLAUDE.md` and `ARCHITECTURE.md` and are worth a look in every PR:

- **chap-core is untouched.** Only reading and importing. Metrics, thresholds and
  scoring are reused, not reimplemented.
- **Code computes, the LLM phrases.** Numbers and classifications are produced in the
  facts layer, never in a prompt or left for the LLM to work out.
- **Local LLM only.** The LLM runs where the deployer controls it (team decision
  2026-11-25). No calls to external LLM APIs, and no anonymization of location names.
  The facts layer sends derived, aggregated metrics only: no raw case counts, no
  patient-level data. Check that any new field in the facts or prompt respects this.
  The LLM client must document the rule in its config and warn when the host is not
  local. Development exception: Claude (through the OpenAI-compatible endpoint) is
  allowed during development with example or synthetic data only, never real country
  data. Production config must point to a host the deployer controls.
- **No vendor lock-in.** The LLM client works with any local backend (Ollama, vLLM,
  llama.cpp, OpenAI-compatible endpoints). No provider-specific code outside the
  client's adapters.
- **Missing values are `Optional`.** `None` for missing, never `0` or an empty string.
- **Pipeline order is kept:** `adapter → contract → facts → prompt → LLM → check → eval`.
  Each layer only does its own job (see the table in `ARCHITECTURE.md`).
- **No rendering here.** `chap_llm` returns JSON; no PNG or HTML.
- **New code has pytest tests**, and `uv run pytest tests/ -v` is green.
- **PR title is a conventional commit**, no emojis, and the description follows the
  template (Summary / Review needed / Test plan).
- **Tests do not reach into private members** (names starting with an underscore).
