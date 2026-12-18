# Monitoring the scheduled lanes: an external dead-man's switch

**Status: not yet active.** The code below is merged and pings correctly, but no
healthchecks.io-style service is configured yet and none of the three repository secrets exist. Every
ping step currently reports "no healthcheck configured" in its job's step summary rather than
silently doing nothing. See *Setting it up*, below, for what turns this on.

`nightly.yml`, `integrations.yml` and `security.yml` all carry `schedule:` triggers, and all three
carry the same exposure: **GitHub disables a scheduled workflow after 60 days without a *commit* to
the repository** (issues, PRs, releases and tags do not count). A published paper's companion repo
goes quiet by design between releases, which is exactly the condition that trips this.

Nothing inside GitHub can notice this happening to itself. A workflow that watches another workflow
for staleness is itself a scheduled workflow, subject to the identical rule — it dies under the same
silence at the exact moment it would need to fire. That is why this is an *external* switch rather
than a fourth cron lane.

## Mechanism

Each of the three scheduled lanes ends (on success only) with a step using
`.github/actions/heartbeat-ping`, which pings a URL from a repository secret:

| Lane | Secret | Expected period |
|---|---|---|
| `nightly.yml` (`model` job) | `HEALTHCHECK_URL_NIGHTLY` | daily, `0 3 * * *` |
| `integrations.yml` (`external` job) | `HEALTHCHECK_URL_INTEGRATIONS` | weekly, `0 6 * * 1` |
| `security.yml` (`freshness-ping` job) | `HEALTHCHECK_URL_SECURITY` | weekly, `0 6 * * 3` |

The ping fires only when the lane's own guard steps also passed, and only on a `schedule` or
`workflow_dispatch` run — `security.yml` also triggers on `push: branches: [main]`, and pinging
there too would reset the freshness timer on every merge, hiding a corrupted cron expression behind
the next PR. See the comment on each `heartbeat-ping` step for the exact condition, since none of the
three jobs is a flat sequence of unconditional steps.

Once set up (see below), a [healthchecks.io](https://healthchecks.io)-style service is to be
configured with a check per lane, each set to the period above plus a grace window, alerting (email,
or whatever the service supports) when a ping fails to arrive on schedule. That alert is the thing
that survives GitHub silently turning a lane off, a lane hanging past its timeout, or a lane being
deleted outright.

`.github/actions/heartbeat-ping` never fails the lane it reports on: an empty secret (e.g. a fork
with none configured) or a transient outage reaching the healthcheck service are both logged to the
step summary and swallowed, never propagated as a job failure. Letting a monitoring hiccup redden a
real green run would train people to ignore red runs, which is the opposite of the point.

## Setting it up (one-time, human)

1. Create an account at a dead-man's-switch service (healthchecks.io's free tier covers this: three
   checks, generous grace periods). This is an external account this project does not manage —
   analogous to the Hugging Face and Zenodo accounts in `deploy/EXTERNAL_STEPS.md`.
2. Create three checks, one per lane, with these periods and grace windows (the daily lane's
   observed run time is ~3.5 min as of 2026-08-28, so 6 h of grace is generous rather than tight):

   | Check name | Period | Grace | Secret to paste the ping URL into |
   |---|---|---|---|
   | `moldetr-nightly` | 1 day (`0 3 * * *`) | 6 h | `HEALTHCHECK_URL_NIGHTLY` |
   | `moldetr-integrations` | 7 days (`0 6 * * 1`) | 2 days | `HEALTHCHECK_URL_INTEGRATIONS` |
   | `moldetr-security` | 7 days (`0 6 * * 3`) | 2 days | `HEALTHCHECK_URL_SECURITY` |

3. Add the three ping URLs as repository secrets under the exact names in the table above
   (Settings → Secrets and variables → Actions). `gh secret list` on this repo, re-checked
   2026-08-28, still shows only `ZENODO_DEPOSIT_TOKEN` — none of the three exist yet.
4. Verify the switch actually fires before trusting it, with the drill in *Alert drill* below. Do
   not pause a check to test it: pausing suppresses monitoring, so a paused check never raises a
   missed-ping alert and the test would pass or fail for the wrong reason. A monitor nobody has seen
   fire is not a monitor — the same discipline this repo already applies to every other guard.

Until the secrets are set, every ping step visibly reports "no healthcheck configured" in its job's
step summary rather than silently doing nothing — check there if a lane's freshness state is in
doubt.

## How this switch is actually verified

`tests/test_workflow_freshness.py` asserts only that the mechanism is wired correctly (a scheduled
lane pings on success and only on success, the secret names agree between the workflows and this
doc, and — after a guard audit — that a heartbeat step living in its own job declares a `needs:`
gating it, since GitHub does not implicitly gate a standalone job the way it gates a later step in
the same job). None of that is evidence a ping was ever *delivered*: that verification is
observational, not automated, and has two parts. Read a dispatched run's step summary and confirm it
says `freshness ping OK for <lane>` rather than `no healthcheck configured` (a green run proves
nothing on its own — `heartbeat-ping` exits 0 on every path by design, see *Mechanism* above). And,
per step 4 above, run the *Alert drill* below and confirm the alert and the recovery notification
actually arrive. A green `test_workflow_freshness` run is not a substitute for either.

## What this does not cover

- It reports that a scheduled run **happened and its own guard steps passed**, not that the checks
  those steps run are themselves sufficient — `tests/test_integrations_isolation.py` and the
  "fail if the lane did not actually run the tests" step in `nightly.yml` are what keep the guards
  honest; this switch only says the lane still executes at all.
- It does not distinguish "GitHub disabled the schedule" from "the workflow file has a syntax error"
  from "the runner queue is starved" — any of these stops the ping, and the alert is the same. Given
  how rarely this fires, that ambiguity is acceptable; the first move on an alert is to check the
  Actions tab for the lane in question.
- A third scheduled workflow added later without a `heartbeat-ping` step is caught by
  `tests/test_workflow_freshness.py`, not by this document — the test is the enforcement, this file
  is the explanation.

## Alert drill (external, not yet performed)

Nothing below has been done. This change created no account, check, secret or notification channel and
sent no live notification. The drill needs the maintainer's approval first, because it sends a real
message to a real recipient.

1. **Approve the recipient.** Name the one address or channel that may receive the test alert. Use
   only that. Do not point a drill at a shared or third-party channel.
2. **Create a labelled temporary check** in the monitoring service, named so nobody mistakes it for a
   production lane (for example `moldetr-DRILL-<date>-delete-me`). Give it a short period and a short
   grace window, a few minutes in total, and attach only the approved recipient. Keep it **active**
   for the whole drill. Pausing suppresses monitoring, so a paused check cannot alert.
3. **Start the clock.** Send one success ping to the drill check so it is running.
4. **Deliberately omit the next ping** and wait past period plus grace. Record the UTC time the alert
   actually arrives at the approved recipient (the alert receipt). An alert that the service lists as
   sent is not receipt.
5. **Send the recovery ping** and record the UTC time the recovery notification arrives (the recovery
   receipt). Then delete the drill check.
6. **Tie the production heartbeats to the right runs.** The three lanes ping only from a successful run
   on `refs/heads/main` triggered by `schedule` or `workflow_dispatch`
   (`nightly.yml`'s ping step is guarded by `github.ref == 'refs/heads/main'`; `integrations.yml` and
   `security.yml` add the event test). A push, a pull request, a branch dispatch, a failure or a
   cancellation must not renew the signal. After the repository secrets exist, dispatch each lane
   once on `main`, read its step summary for `freshness ping OK for <lane>`, and match the service's
   recorded ping time to that run's start time. Only then restore the production schedules and
   grace windows from the setup table.

Record the check name, schedule and timezone, the workflow run URL, the `freshness ping OK` summary
line, and the three receipt times. Do not write ping URLs or credentials into the repository. A lane
whose summary says `no healthcheck configured` has no secret, and its freshness watch is not active.
The service's own documentation on period, grace and pausing should be re-read when the drill is run,
because this file records its behaviour as understood on 2026-11-09 and has not re-verified it.
