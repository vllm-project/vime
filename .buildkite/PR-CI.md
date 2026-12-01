# Native Buildkite CI for fork PRs

Fork PRs get CPU checks on every head. Apply `ready` and one or more platform
labels once. Each later push to that PR creates a fresh waiting build for each
selected platform. Follow its commit-status link after CPU checks pass, select
the suites and unblock the current head. Intermediate heads can be ignored.
Removing either label withdraws admission for work that has not been uploaded.

| Pipeline | Label in addition to ready | Choices |
|---|---|---|
| `vime-pr-cpu` | Automatic | Seven existing CPU checks |
| `vime-ci` | `cuda-test` | Existing CUDA menu: short, vllm-config, megatron, vime-customized, precision, ckpt |
| `vime-amd-ci` | `amd-test` | ROCm short and/or vllm-config; original GPU counts and soft-fail policy |
| `vime-npu-ci` | `npu-test` | Ascend smoke, or build a candidate and smoke-test its digest |

## Operator setup

1. Land both branch changes. Create `ready`, `cuda-test`, `amd-test` and
   `npu-test` on upstream GitHub. Users with upstream label permission can
   admit a PR. Check that automation cannot add these labels from author input.
   This flow uses native GitHub webhooks and needs no dispatch Action or
   Buildkite write API token in GitHub Secrets.
2. Connect all four pipelines to `vllm-project/vime`. Enable GitHub PR events,
   **Allow builds from third-party forked repositories**, **Build when pull
   request is opened or updated**, fork branch name prefixing (identical on all
   four), normal PR head checkout, and commit status updates. Enable label-change
   builds on hardware pipelines. Keep CPU label triggers off. Ensure the full
   GitHub PR payload is available to the agent as `buildkite:webhook`.
3. Configure **Filter builds using a conditional** at the pipeline/provider
   level *before* enabling fork events. Use the following PR condition on the
   NPU pipeline; substitute its platform label for both occurrences of
   `npu-test` on CUDA and AMD.

   ```text
   build.source == "webhook" && build.source_event == "pull_request" &&
   build.pull_request.repository.fork == true &&
   (build.pull_request.base_branch == "main" || build.pull_request.base_branch == "ascend") &&
   build.pull_request.labels includes "ready" &&
   build.pull_request.labels includes "npu-test" &&
   (build.source_action == "synchronize" ||
    (build.source_action == "labeled" &&
     (build.pull_request.label == "ready" || build.pull_request.label == "npu-test")))
   ```

   Enable storage of the native PR payload in Buildkite build metadata where
   required by your provider configuration. On the dedicated CPU pipeline admit fork PR actions `opened`, `reopened`
   and `synchronize` on those two bases, without label requirements. For any
   existing pipeline serving protected pushes or schedules, OR the PR condition
   with its specific trusted event/branch condition; keep the legacy uploader
   confined to those trusted builds. Preserve existing same-repository workflows
   separately as needed. Never leave an unconditional checkout-and-upload step
   active on fork PRs. Enable duplicate-build suppression, skip/cancel intermediate
   builds and inspect the configured status for blocked builds (pending/running).
4. Install the **literal step** from [pr-bootstrap.yml](pr-bootstrap.yml) in
   Settings → Steps for PRs. Disable repository-local hooks on PR agents. The
   control step skips checkout, fetches upstream CI code and pins its revision
   across selection and release. CPU uses the PR base's protected configuration;
   CUDA uses that base, AMD uses upstream main, NPU uses upstream ascend.
   Protect both branches. Provision Git, Python 3.10+, PyYAML and Buildkite agent
   v3.136+ on the `vime-pr-upload` control queue in each participating cluster.
5. Supply `VIME_CPU_READ_TOKEN` (Buildkite `read_builds` access to
   `vime-pr-cpu`) and a repo-read `VIME_GITHUB_READ_TOKEN` for authenticated
   GitHub API rate limits **only on hardware control agents**. Workers must not
   receive them. The controller waits up to 90 minutes for the exact PR/commit,
   requires all seven CPU step keys to have passed and rechecks head and labels
   on release. Reserve CPU bootstrap capacity independently of hardware waiters.
   A timeout or API failure stops dispatch; retry the control job after recovery.
6. Use an isolated CPU-only cluster with disposable workers, and separate
   trusted upload and worker queues/tokens. Only control agents may upload/edit
   steps. Allow the CPU uploader to set the PR-base and fork build metadata;
   withhold metadata write permission from untrusted CPU test processes. Restrict Buildkite unblock, retries and manual builds to existing CI
   operators. Set scheduler-enforced per-platform device limits, concurrency,
   runtime and retry budgets. Isolate egress, writable caches, credentials and
   nodes from trusted builds; existing ROCm jobs use privileged Docker, and
   some CUDA jobs require host paths or privileged pods. Only enable a platform
   once those workloads are isolated. Configure worker checkout and runner
   images so Git can verify the requested SHA before the suite starts.
7. Ascend smoke needs the ascend-a3 workers, prebuilt image and test files on
   the PR head. For candidate images follow the Ascend branch's NPU CI README.
   Candidate builds stay disabled until the isolated builder and PR registry are
   configured. Preserve existing non-PR nightly/image publishing settings.
8. Verify with a real fork: plain push runs CPU only; each label order opens
   the correct menus; A then B with labels retained opens B's menu after B's CPU;
   unblocking A or removing labels before release uploads zero new workers.
   Test CPU failure, skipped checks, repeated label delivery, multi-select,
   cancellation and resource reclamation. Check actual worker counts and
   status URLs on the tested SHA. Move any always-on required check to
   `buildkite/vime-pr-cpu` after observing it pass. To roll back, disable the
   three hardware PR trigger clauses and cancel outstanding fork builds.

Reference: [Buildkite GitHub events](https://buildkite.com/docs/pipelines/source-control/github),
[conditional filters](https://buildkite.com/docs/pipelines/configure/conditionals),
[agent token isolation](https://buildkite.com/docs/agent/self-hosted/scoped-agent-tokens).
