# Platform CI on Buildkite

The three labels independently admit a PR to a platform pipeline. Labels stay
on the PR across pushes. Each admitted commit runs that platform's existing
checks and opens its existing suite gate. Operators choose the desired commit's
suites in Buildkite; intermediate commits can be ignored.

| Label | Pipeline | Checks and suite choices |
|---|---|---|
| `ready` | `vime-ci` | Existing pre-commit and CPU jobs; CUDA short, vllm-config, megatron, vime-customized, precision, ckpt |
| `amd-test` | `vime-amd-ci` | ROCm short and/or vllm-config, retaining each job's existing GPU count and soft-fail policy |
| `npu-test` | `vime-npu-ci` | Existing NPU pre-commit; smk or image-build (which includes smk); existing scheduled suites |

A PR without one of these labels does not automatically start its platform's
Buildkite checks, including pre-commit. CUDA and NPU keep pre-commit inside
their existing pipelines. AMD keeps its ROCm entry and now offers suite groups.
All platforms run independently. Merge policy should use the applicable checks
on the current commit.

## GitHub and Buildkite settings

1. Merge the main and ascend PRs. Create or update the three GitHub labels.
   Anyone with upstream label permission can authorize a platform; audit any
   bot that can add these labels from author-controlled input.
2. Use the existing GitHub-Buildkite integration for `vllm-project/vime`.
   In each pipeline's **Settings → GitHub**, configure the following.

   | Option | All three pipelines |
   |---|---|
   | Build when pull request is opened or updated | On |
   | Build when pull request is reopened | On |
   | Build when pull request labels are changed | On |
   | Allow builds from third-party forked repositories | On |
   | Prefix third-party fork branch names | On |
   | Filter builds using a conditional | On |
   | Skip when pull request has existing build for commit and branch | On |
   | Skip when pull request is closed or merged | On |
   | Skip when pull request source is default branch | Off |
   | Update commit statuses | On |

   The following conditions admit labeled PRs and non-PR builds. Keep branch
   push filters and schedules restricted to the site's intended upstream
   branches. Use the pipeline's existing intermediate-build policy.

   **vime-ci**

   ```text
   build.pull_request.id == null || (build.pull_request.labels includes "ready")
   ```

   **vime-amd-ci**

   ```text
   build.pull_request.id == null || (build.pull_request.labels includes "amd-test")
   ```

   **vime-npu-ci**

   ```text
   build.pull_request.id == null || (build.pull_request.labels includes "npu-test")
   ```

3. Replace the PR/branch pipeline upload entry in **Settings → Steps** with the
   literal step in [bootstrap.yml](bootstrap.yml). The bootstrap reads the
   pipeline from the protected upstream base for CUDA, main for AMD and ascend
   for NPU. It fixes that configuration revision for the later suite upload.
   Fork workers execute the build's tested commit. Disable repository-local
   hooks and remove any overlapping upload step that reads the fork's YAML.
4. Provision one trusted CPU upload queue, `vime-pr-upload`, in each platform's
   cluster, with Git, Python 3, PyYAML and Buildkite agent v3.136+ supporting
   `checkout.skip`. Only upload agents need permission to upload or edit steps.
   Execute pre-commit and tests on separate workers without upload permissions
   or control credentials. Use the existing Buildkite build/unblock permissions
   for maintainers and enable rebuilding.
5. Keep the existing test images, hardware queues, BuildKit and registry
   credentials on their intended workers. NPU image builds reuse the existing
   image-build template and SHA-based image tag. If private model downloads need
   `HF_TOKEN`, inject it on the NPU test workers. The uploader leaves this token
   out of generated job environment rather than substituting a control secret.
   Apply the platform's existing device, concurrency and runtime limits.

This flow needs no GitHub Actions dispatcher, shared CPU result service,
`VIME_CPU_READ_TOKEN` or `VIME_GITHUB_READ_TOKEN`. Remove old control-secret
hooks after confirming they have no remaining consumers. An earlier deployment
using `pipeline-pr.yml` must switch to `bootstrap.yml`.

## Manual runs, suites and validation

Buildkite users with build permission can use **New Build** or **Rebuild**
without changing labels. For a manual PR, select its current commit and set
Branch to `refs/pull/NUMBER/head`; native API PR metadata also works. These
builds run their platform checks and pause for suite selection. Rebuild keeps
the original build's commit. GitHub provider filters govern automatic events.

The existing CUDA and NPU generators remain the suite source of truth.
The AMD groups are defined in `pipeline-rocm.yaml`. The small trusted
`scripts/upload_pipeline.py` loads these definitions and uploads the selected
jobs; it does not make cross-platform API requests. Register its CPU regression
tests in `pipeline.yml` and run them with
`python tests/ci/test_pipeline_upload.py`.

Before enabling forks, canary: unlabeled PR (no platform build), each label
individually, sticky labels on the next push, pre-commit failure, suite selection,
manual run, rebuild and cancellation. Confirm the tested SHA and hardware count.
A build waiting at the existing suite gate can report passed/blocked according
to its current policy; verify actual required test jobs before merging.

References: [GitHub triggers](https://buildkite.com/docs/pipelines/source-control/github),
[block inputs](https://buildkite.com/docs/pipelines/configure/step-types/block-step),
[agent token permissions](https://buildkite.com/docs/agent/self-hosted/scoped-agent-tokens).
