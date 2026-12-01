# Native fork PR checks on three Buildkite pipelines

`vime-ci` runs the seven CPU jobs on each fork PR head targeting `main` or
`ascend`. Their group publishes the GitHub commit status **vime/cpu**.
Keep `ready` and any of the platform labels on the PR. After CPU passes, open
the desired commit's Buildkite link to select suites. Only that selection
uploads workers. A push leaves the labels in place and invalidates an old picker.

| Pipeline | Native PR events | Hardware menu |
|---|---|---|
| `vime-ci` | Open/reopen/push runs CPU. With CUDA labels the same build also offers CUDA. A later qualifying label creates a picker-only build that reuses the CPU jobs. | `ready` + `cuda-test`: short, vllm-config, megatron, vime-customized, precision, ckpt |
| `vime-amd-ci` | Matching label or push with the pair | `ready` + `amd-test`: ROCm short and/or vllm-config |
| `vime-npu-ci` | Matching label or push with the pair | `ready` + `npu-test`: prebuilt smoke or candidate image followed by smoke at its digest |

All platforms check the actual CPU job keys and exit codes on a matching
`vime-ci` CPU-producing build, including the fork, base, PR number and full
SHA. A blocked CUDA menu or a later CUDA failure is independent of CPU. A
picker-only build cannot supply CPU evidence. CUDA picker uploads are serialized
per PR/base/SHA. Repeated eligible events reuse an existing live or successful
picker; failed or canceled builds can be retried. Removing a platform label or
pushing another head invalidates unreleased work.

## Settings → GitHub

Connect the three existing pipelines to `vllm-project/vime`. Create the GitHub
labels `ready`, `cuda-test`, `amd-test`, `npu-test`. No GitHub Actions
dispatcher or Buildkite write API token in GitHub Secrets is needed.

| Checkbox | vime-ci | vime-amd-ci | vime-npu-ci |
|---|:---:|:---:|:---:|
| Build when pull request is opened or updated | On | On | On |
| Build when pull request is reopened | On | Off | Off |
| Build when pull request labels are changed | On | On | On |
| Allow builds from third-party forked repositories | On | On | On |
| Prefix third-party fork branch names | On | On | On |
| Filter builds using a conditional | On | On | On |
| Skip when pull request has existing build for commit and branch | **Off** | On | On |
| Skip when pull request is closed or merged | On | On | On |
| Skip when pull request source is default branch | Off | Off | Off |
| Build the test merge commit (if available) | Off | Off | Off |
| Update commit statuses | On | On | On |
| Create a status for each job (enables custom group notifications with default statuses) | **On** | Optional | Optional |

In **Pipeline Settings**, turn both **Skip Intermediate Builds** and **Cancel
Intermediate Builds** off on `vime-ci`. A same-SHA CUDA label build must
never evict its CPU producer. Keep duplicate suppression on AMD/NPU. Those two
can skip/cancel intermediate builds according to their existing branch policy.
All three must have equivalent fork-branch prefixes and the native PR payload
available as `buildkite:webhook` metadata. A blocked gate must report pending/running.

### Copy the filter for each pipeline

These are the **fork PR clauses** for the provider's **Filter builds using a
conditional** field. If a pipeline also handles upstream pushes, schedules or
internal PRs, parenthesize the clause and OR it with the site's existing,
explicitly trusted admission conditions. Scope each legacy upload step to its
corresponding trusted source. Save the old settings before changing them.

### vime-ci

```text
build.source == "webhook" && build.source_event == "pull_request" &&
build.pull_request.repository.fork == true &&
(build.pull_request.base_branch == "main" || build.pull_request.base_branch == "ascend") &&
(build.source_action == "opened" || build.source_action == "reopened" ||
 build.source_action == "synchronize" ||
 (build.source_action == "labeled" &&
  (build.pull_request.label == "ready" || build.pull_request.label == "cuda-test") &&
  (build.pull_request.labels includes "ready") && (build.pull_request.labels includes "cuda-test")))
```

### vime-amd-ci

```text
build.source == "webhook" && build.source_event == "pull_request" &&
build.pull_request.repository.fork == true &&
(build.pull_request.base_branch == "main" || build.pull_request.base_branch == "ascend") &&
(build.pull_request.labels includes "ready") && (build.pull_request.labels includes "amd-test") &&
(build.source_action == "synchronize" ||
 (build.source_action == "labeled" &&
  (build.pull_request.label == "ready" || build.pull_request.label == "amd-test")))
```

### vime-npu-ci

```text
build.source == "webhook" && build.source_event == "pull_request" &&
build.pull_request.repository.fork == true &&
(build.pull_request.base_branch == "main" || build.pull_request.base_branch == "ascend") &&
(build.pull_request.labels includes "ready") && (build.pull_request.labels includes "npu-test") &&
(build.source_action == "synchronize" ||
 (build.source_action == "labeled" &&
  (build.pull_request.label == "ready" || build.pull_request.label == "npu-test")))
```

## Steps, queues and secrets

1. Before enabling fork events, install the trusted step and scope every legacy
   upload step to its intended upstream builds. Land both base-branch changes. Install the **literal step** from
   [pr-bootstrap.yml](pr-bootstrap.yml) under **Settings → Steps** on all three
   pipelines. Disable repository-local hooks. Restrict old upload steps before
   enabling forks. The controller skips PR checkout, reads upstream code and pins
   its revision for release. CPU/CUDA definitions come from the protected base;
   AMD uses main and NPU uses ascend.
2. Provision trusted CPU queues `vime-pr-upload` (bootstrap/release) and
   `vime-pr-admit` (wait for CPU and offer a picker) in the participating
   clusters. Reserve independent capacity: hardware waiters must not starve the
   CPU upload or worker queues. Both control queues need Git, Python 3.10+,
   PyYAML and Buildkite agent v3.136+. The admission wait is bounded at 90
   minutes; retry the control job after a timeout or provider outage.
3. Store the following variables on **control agents only**. For Buildkite
   Secrets, use **Agents → cluster → Secrets → New Secret**, restrict access
   to the intended control queues and pipelines, and load the values in the
   control agent environment hook. Do not set tokens on the whole pipeline.

   | Variable | Scope |
   |---|---|
   | `VIME_CPU_READ_TOKEN` | Buildkite API identity with `read_builds` on `vllm/vime-ci`. Supply on all three pipelines' control queues, including CUDA. |
   | `VIME_GITHUB_READ_TOKEN` | GitHub PR read access to the upstream vime repo for head and labels; recommended to avoid anonymous polling limits. Same control queues. |
   | `VIME_NPU_PR_REPOSITORY` | NPU control queues only. Candidate registry repository name; leave unset to offer only prebuilt smoke. |

   Example hook fragment for dedicated control agents:

   ```bash
   set -e
   VIME_CPU_READ_TOKEN="$(buildkite-agent secret get VIME_CPU_READ_TOKEN)"
   VIME_GITHUB_READ_TOKEN="$(buildkite-agent secret get VIME_GITHUB_READ_TOKEN)"
   export VIME_CPU_READ_TOKEN VIME_GITHUB_READ_TOKEN
   ```

4. Separate untrusted CPU workers, hardware workers and control agents using
   dedicated infrastructure and queue-bound tokens. Only control agents may
   upload/edit steps, read control secrets or set admission metadata. Do not
   expose the agent token, cloud credentials or host to the PR test processes.
   Bound hardware concurrency, duration, retries and caches. Existing ROCm
   tests use privileged Docker and some CUDA tests require host paths/privileged
   pods; enable these suites only on isolated workers. For NPU candidate builds
   provision the separate ARM64 `vime-npu-pr-image` queue and PR-only registry
   credentials as described in the ascend branch's NPU CI README. The image
   worker must be able to publish the candidate digest as build metadata.
5. Canary a fork before changing required checks. Verify plain push, CPU
   failure, late CUDA label (including while CPU is still running), sticky
   labels on the next push, both label orders, duplicate events, stale picker,
   multiple platforms and cancellation. Confirm **vime/cpu** is green after
   the seven CPU jobs even with CUDA blocked or failed. Select `vime/cpu`
   from Buildkite as the required CPU status only after observing it.
   CUDA suite results have a separate group context `vime/cuda`. Verify URLs
   and queue allocations on the tested head. To roll back, disable fork events
   and cancel outstanding fork builds while preserving trusted branch settings.

References: [GitHub triggers](https://buildkite.com/docs/pipelines/source-control/github),
[group commit statuses](https://buildkite.com/docs/pipelines/source-control/github#customizing-commit-statuses),
[conditional filters](https://buildkite.com/docs/pipelines/configure/conditionals),
[agent tokens](https://buildkite.com/docs/agent/self-hosted/scoped-agent-tokens).
