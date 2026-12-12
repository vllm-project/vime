"""Shared performance-guard framework for NPU RL training tests.

Used by ``tests/performance/test_*.py``: each test script keeps its training
parameters exactly like a normal vime test script, then calls
:func:`run_guarded_training` instead of ``U.execute_train``.

Extension points (each is one class or one line):

    MetricSpec      add a metric: append one entry to DEFAULT_METRICS
    Check (ABC)     add a judgement rule: subclass + register in CHECKS
    ChartRenderer   add a chart layout: subclass + pass to PerfGuard
    Reporter (ABC)  add an output sink: subclass + pass to PerfGuard(reporters=...)
    BaselineStore   change where baselines live: pass another store

Each run looks for ``tests/performance/test_<case>.json``. If found, it is used
as the baseline and refreshed afterwards; if not, the run writes it and only
draws the single-curve chart.

Environment knobs:
    PERF_BASELINE_PATH=<dir>    baseline directory (default: tests/performance)
    PERF_OUT_DIR=<dir>          artifact directory (default: <repo>/perf_output)
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_PERF_OUT_DIR = os.path.join(REPO_ROOT, "perf_output")
ANSI_RE = r"\x1b\[[0-9;]*m"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricSpec:
    """One per-step metric plus the rules used to judge it."""

    name: str
    pattern: str
    label: str
    checks: tuple[str, ...] = ("band",)
    direction: str = "lower"  # "lower" or "higher" is better
    tolerance: float = 0.15
    absolute: float | None = None
    # Trendless metrics get a wider y range so the noise reads as a wavy line.
    flat: bool = False


DEFAULT_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("step_time", r"perf/step_time':\s*([\d.]+)", "step_time (s)", checks=("mean_ratio",), tolerance=0.05),
    MetricSpec(
        "rollout_time", r"perf/rollout_time':\s*([\d.]+)", "rollout_time (s)", checks=("mean_ratio",), tolerance=0.05
    ),
    MetricSpec(
        "train_time", r"perf/train_time':\s*([\d.]+)", "train_time (s)", checks=("mean_ratio",), tolerance=0.05
    ),
    MetricSpec(
        "update_weights_time",
        r"perf/update_weights_time':\s*([\d.]+)",
        "update_weights (s)",
        checks=("mean_ratio",),
        tolerance=0.05,
        flat=True,
    ),
    MetricSpec(
        "tokens_per_gpu_per_sec",
        r"perf/tokens_per_gpu_per_sec':\s*([\d.]+)",
        "rollout tokens / gpu / s",
        checks=("mean_ratio",),
        direction="higher",
        tolerance=0.05,
        flat=True,
    ),
    MetricSpec(
        "actor_train_tok_per_s",
        r"perf/actor_train_tok_per_s':\s*([\d.]+)",
        "train tokens / s",
        checks=("mean_ratio",),
        direction="higher",
        tolerance=0.05,
        flat=True,
    ),
    MetricSpec(
        "abs_diff",
        r"train_rollout_logprob_abs_diff':\s*([\d.]+)",
        "train_rollout_logprob_abs_diff",
        checks=("gate",),
        absolute=0.1,
        tolerance=0.10,
        flat=True,
    ),
    MetricSpec(
        "raw_reward",
        r"rollout/raw_reward':\s*([\d.]+)",
        "raw_reward",
        checks=("auc",),
        direction="higher",
        tolerance=0.05,
    ),
)

METRICS_BY_NAME = {spec.name: spec for spec in DEFAULT_METRICS}


def parse_metrics(log_path, specs: Sequence[MetricSpec] = DEFAULT_METRICS):
    """Return {metric: [per-step values]} parsed from the training log."""
    import re

    with open(log_path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    text = re.sub(ANSI_RE, "", text)
    return {spec.name: [float(m) for m in re.findall(spec.pattern, text)] for spec in specs}


# ---------------------------------------------------------------------------
# Judgement
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    metric: str
    actual: object
    limit: object
    passed: bool
    verdict: str = ""  # "pass" / "fail" / "inconclusive"; derived when empty
    detail: dict = field(default_factory=dict)

    def result_verdict(self) -> str:
        return self.verdict or ("pass" if self.passed else "fail")

    def as_dict(self):
        return {
            "metric": self.metric,
            "actual": self.actual,
            "limit": self.limit,
            "pass": self.passed,
            "verdict": self.result_verdict(),
            "detail": self.detail,
        }


class Check(ABC):
    """A judgement rule. ``evaluate`` returns None when it cannot judge."""

    name: str = ""

    @abstractmethod
    def evaluate(self, spec: MetricSpec, series: Sequence[float], baseline_curves: dict) -> CheckResult | None: ...


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _var(values):
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return sum((v - m) ** 2 for v in values) / (len(values) - 1)


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def _median(values: Sequence[float]) -> float:
    return _quantile(values, 0.5)


class BaselineStore:
    """Baselines live in the repo next to the test scripts.

    ``load()`` reads ``<PERF_BASELINE_PATH>/<case>.baseline.json`` (default
    ``tests/performance``). ``save()`` is only used when refreshing the
    committed baseline.
    """

    def __init__(self, directory: str = None):
        self.directory = directory or os.environ.get("PERF_BASELINE_PATH") or HERE

    def path(self, case: str) -> str:
        return os.path.join(self.directory, f"test_{case}_baseline.json")

    def load(self, case: str):
        path = self.path(case)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            data = json.load(f)
        print(f"[perf] baseline loaded from {path}")
        return data

    def save(self, case: str, metrics: dict, merge: bool = False) -> str:
        path = self.path(case)
        if merge and os.path.exists(path):
            with open(path) as f:
                previous = json.load(f).get("curves") or {}
            merged = {}
            for key, vals in metrics.items():
                prev_vals = previous.get(key) or []
                n = min(len(prev_vals), len(vals))
                merged[key] = [round(_median([prev_vals[i], vals[i]]), 4) for i in range(n)]
                merged[key] += [round(v, 4) for v in vals[n:]]
            metrics = merged

        payload = {
            "case": case,
            "curves": {k: [round(v, 4) for v in vals] for k, vals in metrics.items()},
        }
        path = self.path(case)
        os.makedirs(self.directory, exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        print(f"[perf] baseline written to {path}")
        return path


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

UNITS = {
    "step_time": "seconds",
    "rollout_time": "seconds",
    "train_time": "seconds",
    "update_weights_time": "seconds",
    "tokens_per_gpu_per_sec": "tokens/s/gpu",
    "actor_train_tok_per_s": "tokens/s",
    "raw_reward": "reward",
    "abs_diff": "logprob diff",
}


_MATPLOTLIB = None
_MATPLOTLIB_TRIED = False


def _installed_versions():
    from importlib import metadata

    versions = {}
    for dist in metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            key = name.lower().replace("_", "-").replace(".", "-")
            versions.setdefault(key, dist.version)
    return versions


def _restore_versions(names, before):
    if not names:
        return True
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--quiet",
        "--disable-pip-version-check",
        "--no-cache-dir",
        "--no-deps",
        *[f"{name}=={before[name]}" for name in names],
    ]
    print(f"[perf] restoring dependencies: {' '.join(names)}", flush=True)
    try:
        subprocess.run(cmd, check=True)
    except Exception as exc:
        print(f"[perf] dependency restore failed: {exc}", flush=True)
        return False
    after = _installed_versions()
    failed = [name for name in names if after.get(name) != before[name]]
    if failed:
        print(f"[perf] dependency restore incomplete: {', '.join(failed)}", flush=True)
        return False
    return True


def _ensure_matplotlib():
    """Import matplotlib, installing it on demand before the first chart."""
    global _MATPLOTLIB, _MATPLOTLIB_TRIED
    if _MATPLOTLIB is not None:
        return _MATPLOTLIB
    if _MATPLOTLIB_TRIED:
        return None
    _MATPLOTLIB_TRIED = True
    try:
        import matplotlib as mpl

        print(
            f"[perf] matplotlib {mpl.__version__} available; numpy {_installed_versions().get('numpy')}",
            flush=True,
        )
        _MATPLOTLIB = mpl
        return mpl
    except ImportError:
        pass
    before = _installed_versions()
    if "numpy" not in before:
        print("[perf] numpy version is unknown; skipping matplotlib install", flush=True)
        return None
    fd, constraints_path = tempfile.mkstemp(prefix="perf-constraints-", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for name, version in sorted(before.items()):
                if name != "matplotlib":
                    handle.write(f"{name}=={version}\n")
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "--constraint",
            constraints_path,
            "matplotlib",
        ]
        print(f"[perf] installing matplotlib: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        after = _installed_versions()
        changed = [
            name
            for name, version in sorted(before.items())
            if name != "matplotlib" and name in after and after[name] != version
        ]
        if changed:
            detail = ", ".join(f"{name} {before[name]}->{after[name]}" for name in changed)
            print(
                f"[perf] dependency versions changed; restoring and skipping charts: {detail}",
                flush=True,
            )
            _restore_versions(changed, before)
            return None
    except Exception as exc:
        print(f"[perf] matplotlib install failed: {exc}", flush=True)
        return None
    finally:
        try:
            os.remove(constraints_path)
        except OSError:
            pass
    try:
        import matplotlib as mpl

        print(
            f"[perf] matplotlib {mpl.__version__} installed; numpy {after.get('numpy')} unchanged",
            flush=True,
        )
        _MATPLOTLIB = mpl
        return mpl
    except ImportError as exc:
        print(f"[perf] matplotlib still unavailable: {exc}", flush=True)
        return None


class ChartRenderer(ABC):
    """Renders the per-step curves; returns the produced image paths."""

    @abstractmethod
    def render(self, case: str, series: dict, baseline, results, out_path: str) -> list[str]: ...


class QuadChart(ChartRenderer):
    """Three charts so each one stays readable in the annotation panel."""

    groups = (
        ("time", ("step_time", "rollout_time", "train_time", "update_weights_time"), 4.2),
        ("throughput", ("tokens_per_gpu_per_sec", "actor_train_tok_per_s"), 4.0),
        ("precision", ("raw_reward", "abs_diff"), 4.0),
    )

    def render(self, case, series, baseline, results, out_path):
        stem = os.path.splitext(out_path)[0]
        paths = []
        for label, panels, row_height in self.groups:
            path = f"{stem}_{label}.png"
            if self._render_group(label, panels, row_height, case, series, baseline, results, path):
                paths.append(path)

        # Optional per-metric images (PERF_CHART_ARTIFACTS=all). By default
        # only the three grouped images are kept so the Artifacts tab stays
        # readable; the annotation always embeds the grouped ones.
        if os.environ.get("PERF_CHART_ARTIFACTS") == "all":
            for _, panels, _ in self.groups:
                for name in panels:
                    single = f"{stem}_{name}.png"
                    self._render_group(name, (name,), 3.0, case, series, baseline, results, single)
        return paths

    def _render_group(self, label, panels, row_height, case, series, baseline, results, out_path):
        try:
            matplotlib = _ensure_matplotlib()
            if matplotlib is None:
                return None
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.ticker import MaxNLocator
        except ImportError:
            print("[perf] matplotlib not available, skipping chart")
            return None

        curves = (baseline or {}).get("curves") or {}
        judged = {r.metric: r.result_verdict() for r in results}
        verdicts = list(judged.values())
        overall = (
            "FAIL"
            if "fail" in verdicts
            else "INCONCLUSIVE" if "inconclusive" in verdicts else "PASS" if verdicts else "NOT CALIBRATED"
        )
        rows = len(panels)
        plt.rcParams.update(
            {
                "font.size": 10,
                "axes.titlesize": 11,
                "axes.labelsize": 9,
                "xtick.labelsize": 9,
                "ytick.labelsize": 9,
                "legend.fontsize": 8,
            }
        )
        fig, axes = plt.subplots(rows, 1, figsize=(20, row_height * rows), squeeze=False)
        axes = axes.ravel()
        fig.suptitle(f"{case} {label} - {overall}", fontsize=13, fontweight="bold", x=0.3)

        for ax, name in zip(axes, panels, strict=True):
            spec = METRICS_BY_NAME.get(name)
            values = series.get(name, [])
            if not spec or not values:
                # Keep the slot so a missing metric does not silently shrink
                # the chart into a "swallowed" panel.
                ax.text(
                    0.5,
                    0.5,
                    f"no data: {name}",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="gray",
                )
                ax.set_title(name, fontsize=13, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            base_curve = curves.get(name)
            plotted = list(values)
            if base_curve:
                n = min(len(values), len(base_curve))
                ax.plot(range(n), base_curve[:n], color="#4c78a8", lw=1.1, label="baseline")
                plotted.extend(base_curve[:n])
            ax.plot(range(len(values)), values, color="#c0392b", lw=1.1, ls="--", label="new")

            lo, hi = min(plotted), max(plotted)
            span = hi - lo
            if span <= 0:
                span = abs(hi) * 0.1 or 1.0
            if spec.flat:
                data_mean = _mean(plotted)
                data_sd = math.sqrt(_var(plotted))
                half = max(5.0 * data_sd, span * 0.5, 1e-9)
                lower = data_mean - half
                if min(plotted) >= 0:
                    lower = max(0.0, lower)
                ax.set_ylim(lower, data_mean + half)
            else:
                ax.set_ylim(lo - 0.06 * span, hi + 0.12 * span)

            if spec.absolute is not None:
                lo, hi = min(values), max(values)
                span = max(hi - lo, 1e-12)
                if spec.absolute <= hi + 3 * span:
                    ax.axhline(spec.absolute, color="crimson", ls="--", lw=1, label=f"limit {spec.absolute}")
                else:
                    ax.text(
                        0.99,
                        0.02,
                        f"limit {spec.absolute} (off-scale)",
                        transform=ax.transAxes,
                        ha="right",
                        va="bottom",
                        fontsize=8,
                        color="crimson",
                    )

            ax.set_title(
                f"{spec.label}  [{judged.get(name, 'n/a').upper()}]", loc="left", fontsize=11, fontweight="bold"
            )
            ax.set_xlabel("rollout step", fontsize=9)
            ax.set_ylabel(UNITS.get(name, ""), fontsize=9)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.25, color="gray", lw=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(fontsize=8, loc="upper right", framealpha=0.9)

        # Keep the plot on the left 3/5 of a wider canvas; the right side stays
        # empty on purpose so the annotation panel does not stretch the chart.
        fig.tight_layout(rect=(0, 0, 0.6, 0.985), h_pad=1.5)
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        print(f"[perf] chart written to {out_path}")
        return out_path


# ---------------------------------------------------------------------------
# Reporters
# ---------------------------------------------------------------------------


def _run_agent(args, input=None, timeout=120):
    """Run buildkite-agent without letting it block the job forever."""
    try:
        subprocess.run(args, input=input, text=True, check=False, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"[perf] {args[1]} failed: {exc}")


class Reporter(ABC):
    """A place a judgement result is sent to."""

    @abstractmethod
    def emit(
        self,
        case: str,
        results: list[CheckResult],
        path: str | None,
        localization: Sequence[CheckResult] = (),
        overall: str | None = None,
        artifacts: Sequence[str] = (),
    ) -> None: ...


class ConsoleReporter(Reporter):
    def emit(self, case, results, path, localization=(), overall=None, artifacts=()):
        print("\n" + markdown_table(case, results, localization, overall) + "\n")


class AnnotationReporter(Reporter):
    """Post the result table plus any chart images to the build page.

    Artifacts are published by the step's ``artifact_paths``; the annotation
    embeds them through ``artifact://`` links, which Buildkite resolves when
    the annotation is viewed.
    """

    def __init__(self, context: str = "performance-guard", artifacts: Sequence[str] = (), scope: str | None = None):
        self.context = context
        self.artifacts = tuple(artifacts)
        # "job" posts one panel per step: it shows on the step page and in the
        # build's Annotations tab (labelled by job), so there is no duplicate.
        # "build" keeps it only on the build page; "both" posts two copies.
        self.scope = scope or os.environ.get("PERF_ANNOTATION_SCOPE", "job")

    @staticmethod
    def _agent() -> str | None:
        return shutil.which("buildkite-agent") or shutil.which("buildkite-agent.exe")

    def emit(self, case, results, path, localization=(), overall=None, artifacts=()):
        if os.environ.get("BUILDKITE") != "true":
            return
        agent = self._agent()
        if not agent:
            return
        markdown = markdown_table(case, results, localization, overall)
        for artifact in artifacts or self.artifacts:
            if not os.path.exists(artifact):
                continue
            name = os.path.basename(artifact)
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".svg")):
                continue
            rel = os.path.relpath(artifact).replace("\\", "/")
            url = f"artifact://{rel}"
            # width="50%" keeps the chart compact in the annotation;
            # the link opens the full-size artifact.
            markdown += f'\n\n<a href="{url}"><img src="{url}" ' f'alt="{name}" width="50%"></a>'
        if overall is None:
            verdicts = [r.result_verdict() for r in results]
            overall = "fail" if "fail" in verdicts else ("inconclusive" if "inconclusive" in verdicts else "pass")
        style = {"fail": "error", "inconclusive": "warning"}.get(overall, "success")
        scopes = ["build", "job"] if self.scope == "both" else [self.scope]
        for scope in scopes:
            _run_agent(
                [agent, "annotate", "--append", "--scope", scope, "--style", style, "--context", self.context],
                input=markdown,
            )

    def emit_images(self, case, artifacts, context=None, style="info"):
        """Post only the chart images, without a comparison table."""
        if os.environ.get("BUILDKITE") != "true":
            return
        agent = self._agent()
        if not agent:
            return
        markdown = f"**{case} baseline saved** (single run, no comparison)"
        for artifact in artifacts or self.artifacts:
            if not os.path.exists(artifact):
                continue
            name = os.path.basename(artifact)
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".svg")):
                continue
            rel = os.path.relpath(artifact).replace("\\", "/")
            url = f"artifact://{rel}"
            markdown += f'\n\n<a href="{url}"><img src="{url}" ' f'alt="{name}" width="50%"></a>'
        scopes = ["build", "job"] if self.scope == "both" else [self.scope]
        for scope in scopes:
            _run_agent(
                [
                    agent,
                    "annotate",
                    "--append",
                    "--scope",
                    scope,
                    "--style",
                    style,
                    "--context",
                    context or self.context,
                ],
                input=markdown,
            )


class JsonReporter(Reporter):
    def emit(self, case, results, path, localization=(), overall=None, artifacts=()):
        if not path:
            return
        with open(path, "w") as f:
            json.dump(
                {
                    "case": case,
                    "results": [r.as_dict() for r in results],
                    "localization": [r.as_dict() for r in localization],
                    "overall": overall,
                },
                f,
                indent=2,
            )
        print(f"[perf] metrics written to {path}")


def _display_metric(metric: str) -> str:
    """Use the human label in tables; keep unknown (derived) names as-is."""
    trend = metric.endswith("_trend")
    base = metric[:-6] if trend else metric
    spec = METRICS_BY_NAME.get(base)
    label = spec.label if spec else base
    return f"{label} (trend)" if trend else label


def _fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    magnitude = abs(value)
    if magnitude >= 100:
        return f"{value:.1f}"
    if magnitude >= 10:
        return f"{value:.2f}"
    return f"{value:.4f}"


def markdown_table(
    case, results: Iterable[CheckResult], localization: Iterable[CheckResult] = (), overall: str | None = None
) -> str:
    results = list(results)
    if overall is None:
        verdicts = [r.result_verdict() for r in results]
        overall = "fail" if "fail" in verdicts else ("inconclusive" if "inconclusive" in verdicts else "pass")
    lines = [
        f"**Performance guard: `{case}`**",
        "",
        f"Overall: **{overall.upper()}**",
    ]
    lines += [
        "",
        "| metric | new | baseline | vs baseline | verdict |",
        "|---|---|---|---|---|",
    ]
    for row in results:
        detail = row.detail or {}
        ratio = detail.get("ratio")
        if isinstance(ratio, (int, float)):
            pct = (ratio - 1) * 100
            if abs(pct) < 0.05:
                delta = "0.0%"
            else:
                base_name = row.metric[:-6] if row.metric.endswith("_trend") else row.metric
                spec = METRICS_BY_NAME.get(base_name)
                direction = spec.direction if spec else "lower"
                improved = (direction == "lower" and pct < 0) or (direction == "higher" and pct > 0)
                css = "bg-green" if improved else "bg-red"
                delta = f'<span class="{css} white px1">' f"{pct:+.1f}%</span>"
        else:
            delta = "—"
        raw_verdict = row.result_verdict().upper()
        label = raw_verdict
        css = {"PASS": "bg-green white", "FAIL": "bg-red white", "INCONCLUSIVE": "bg-yellow black"}.get(raw_verdict)
        verdict = f'<span class="{css} px1">{label}</span>' if css else label
        lines.append(
            f"| {_display_metric(row.metric)} "
            f"| {_fmt(detail.get('candidate'))} "
            f"| {_fmt(detail.get('baseline'))} "
            f"| {delta} "
            f"| {verdict} |"
        )
    notes = [
        (row, (row.detail or {}).get("extra"))
        for row in results
        if row.result_verdict() != "pass" and (row.detail or {}).get("extra")
    ]
    if notes:
        lines.append("")
        for row, text in notes:
            lines.append(f"- `{_display_metric(row.metric)}`: {text}")
    constraints = [(row, row.detail.get("constraints")) for row in results if (row.detail or {}).get("constraints")]
    if constraints:
        for row, text in constraints:
            lines.append(f"- `{_display_metric(row.metric)}` constraints: {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------


class PerfGuard:
    """Runs every registered check for a case and fans out the results."""

    def __init__(
        self,
        store: BaselineStore | None = None,
        metrics: Sequence[MetricSpec] = DEFAULT_METRICS,
        checks: dict[str, Check] | None = None,
        renderer: ChartRenderer | None = None,
        reporters: Sequence[Reporter] | None = None,
    ):
        self.store = store or BaselineStore()
        self.metrics = tuple(metrics)
        self.checks = dict(checks or CHECKS)
        self.renderer = renderer or QuadChart()
        self.reporters = tuple(reporters or (ConsoleReporter(), AnnotationReporter(), JsonReporter()))

    def evaluate(self, series: dict, baseline) -> list[CheckResult]:
        curves = (baseline or {}).get("curves") or {}
        results = []
        for spec in self.metrics:
            for check_name in spec.checks:
                check = self.checks.get(check_name)
                if check is None:
                    raise KeyError(f"unknown check {check_name!r} for {spec.name}")
                result = check.evaluate(spec, series.get(spec.name, []), curves)
                if result is not None:
                    results.append(result)
        self.last_results = results
        self.localization = []
        return results

    @property
    def overall(self) -> str:
        verdicts = [r.result_verdict() for r in getattr(self, "last_results", [])]
        if "fail" in verdicts:
            return "fail"
        if not verdicts:
            return "inconclusive"
        return "pass"


# ---------------------------------------------------------------------------
# Training + guard orchestration
# ---------------------------------------------------------------------------


class _FdTee:
    """Mirror fd 1/2 to the terminal and keep only metric lines on disk.

    Replacing ``sys.stdout`` only catches this process' Python writes; the
    trainer runs as a child process, so redirect the descriptors, forward
    every chunk to the original stdout, and write only lines matching a
    ``MetricSpec`` pattern to the log file.
    """

    def __init__(self, log_path):
        self._log = open(log_path, "wb", buffering=0)
        self._pattern = re.compile("|".join(f"(?:{spec.pattern})" for spec in DEFAULT_METRICS))
        self._saved_stdout = os.dup(1)
        self._saved_stderr = os.dup(2)
        read_fd, write_fd = os.pipe()
        os.dup2(write_fd, 1)
        os.dup2(write_fd, 2)
        os.close(write_fd)
        self._thread = threading.Thread(target=self._pump, args=(read_fd,), daemon=True)
        self._thread.start()

    def _pump(self, read_fd):
        pending = b""
        with os.fdopen(read_fd, "rb", buffering=0) as source:
            while True:
                try:
                    chunk = source.read(65536)
                except Exception:
                    break
                if not chunk:
                    break
                try:
                    os.write(self._saved_stdout, chunk)
                except OSError:
                    pass
                pending += chunk
                lines = pending.split(b"\n")
                pending = lines.pop()
                for line in lines:
                    self._write_metric(line)
        if pending:
            self._write_metric(pending)

    def _write_metric(self, raw):
        try:
            text = raw.decode("utf-8", errors="ignore")
            if self._pattern.search(text):
                self._log.write(raw + b"\n")
        except Exception as exc:
            try:
                os.write(
                    self._saved_stderr,
                    f"[perf] Error writing metric: {exc}\n".encode("utf-8", errors="ignore"),
                )
            except OSError:
                pass

    def stop(self):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self._saved_stdout, 1)
        os.dup2(self._saved_stderr, 2)
        self._thread.join(timeout=30)
        os.close(self._saved_stdout)
        os.close(self._saved_stderr)
        self._log.close()


def run_guarded_training(
    case, train_args, num_gpus, megatron_model_type, extra_env=None, num_rollout=None, guard=None
):
    """Run training, then judge/plot/report and return the exit code.

    ``guard`` lets a test script pass a custom PerfGuard (extra metrics,
    different checks, another chart layout or reporter).
    """
    import vime.utils.external_utils.command_utils as U

    out_dir = os.environ.get("PERF_OUT_DIR", DEFAULT_PERF_OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"perf_{case}.log")
    json_path = os.path.join(out_dir, f"perf_{case}.json")
    png_path = os.path.join(out_dir, f"perf_{case}.png")

    guard = guard or PerfGuard(
        reporters=(
            ConsoleReporter(),
            AnnotationReporter(),
            JsonReporter(),
        )
    )

    env = {
        "VIME_PLATFORM": "npu",
        "DISABLE_L2_CACHE": "1",
        "VLLM_USE_AOT_COMPILE": "0",
    }
    env.update(extra_env or {})

    print(f"[perf] case={case} gpus={num_gpus} rollout={num_rollout} log={log_path}")
    tee = _FdTee(log_path)
    try:
        U.execute_train(
            train_args=train_args,
            num_gpus_per_node=num_gpus,
            megatron_model_type=megatron_model_type,
            extra_env_vars=env,
        )
    finally:
        tee.stop()

    series = parse_metrics(log_path, guard.metrics)
    print(f"[perf] parsed {len(series.get('step_time', []))} steps")

    baseline = guard.store.load(case)
    baseline_path = guard.store.path(case)
    try:
        baseline_path = os.path.relpath(baseline_path)
    except ValueError:
        pass

    if baseline is None:
        print(f"[perf] no baseline at {baseline_path}; " "writing it and drawing one curve", flush=True)
        guard.store.save(case, series, merge=os.environ.get("PERF_BASELINE_MERGE") == "1")
        charts = guard.renderer.render(case, series, None, [], png_path) or []
        for reporter in guard.reporters:
            if isinstance(reporter, AnnotationReporter):
                reporter.emit_images(case, charts)
        return 0

    print(f"[perf] baseline: {baseline_path}", flush=True)
    results = guard.evaluate(series, baseline)
    charts = guard.renderer.render(case, series, baseline, results, png_path) or []
    files = list(charts) + [json_path]
    for reporter in guard.reporters:
        reporter.emit(
            case,
            results,
            json_path if isinstance(reporter, JsonReporter) else None,
            guard.localization,
            guard.overall,
            files,
        )
    guard.store.save(case, series, merge=os.environ.get("PERF_BASELINE_MERGE") == "1")
    return 1 if guard.overall == "fail" else 0


# ---------------------------------------------------------------------------
# Calculation per the "性能看护计算方式" document (binary pass/fail)
# ---------------------------------------------------------------------------


def _ratio_result(spec, cand, base, ratio, verdict, extra, **detail):
    payload = {
        "candidate": round(_mean(cand), 4),
        "baseline": round(_mean(base), 4),
        "ratio": round(ratio, 4),
        "extra": extra,
    }
    payload.update(detail)
    return CheckResult(
        metric=spec.name,
        actual=f"R={ratio:.4f}",
        limit="threshold in detail",
        passed=verdict == "pass",
        verdict=verdict,
        detail=payload,
    )


TIME_LIKE = ("step_time", "rollout_time", "train_time", "update_weights_time")


class MeanRatioCheck(Check):
    """mean(c)/mean(b) against the 5% tolerance implied by the direction.

    Lower-is-better metrics fail when R > 1.05; higher-is-better metrics fail
    when R < 0.95. Time-like metrics drop the cold first step; throughput
    keeps every step.
    """

    name = "mean_ratio"

    def evaluate(self, spec, series, curves):
        cand = [v for v in series if v and v > 0]
        base = [v for v in (curves.get(spec.name) or []) if v and v > 0]
        if spec.name in TIME_LIKE:
            cand, base = cand[1:], base[1:]
        n = min(len(cand), len(base))
        if n < 1:
            return None
        cand, base = cand[:n], base[:n]

        ratio = _mean(cand) / _mean(base)
        tolerance = spec.tolerance
        if spec.direction == "lower":
            limit = 1 + tolerance
            failed = ratio > limit
            note = f"R {'>' if failed else '<='} {limit:.2f}"
        else:
            limit = 1 - tolerance
            failed = ratio < limit
            note = f"R {'<' if failed else '>='} {limit:.2f}"
        verdict = "fail" if failed else "pass"

        extra = f"mean ratio={ratio:.3f} ({note})"
        return _ratio_result(spec, cand, base, ratio, verdict, extra, threshold=round(limit, 3), n=n)


class AbsDiffGateCheck(Check):
    """abs_diff: absolute gates mean <= 0.1 and max <= 0.3."""

    name = "gate"
    mean_limit = 0.1
    max_limit = 0.3

    def evaluate(self, spec, series, curves):
        values = [v for v in series if v == v]
        if len(values) < 1:
            return None
        mean_c = _mean(values)
        max_c = max(values)
        failed = max_c > self.max_limit or mean_c > self.mean_limit
        verdict = "fail" if failed else "pass"
        base_vals = [v for v in (curves.get(spec.name) or []) if v == v]
        base_mean = _mean(base_vals) if base_vals else None
        extra = f"mean={mean_c:.5f} (<= {self.mean_limit}), " f"max={max_c:.5f} (<= {self.max_limit})"
        return CheckResult(
            metric=spec.name,
            actual=f"mean={mean_c:.5f} max={max_c:.5f}",
            limit=f"mean<={self.mean_limit}, max<={self.max_limit}",
            passed=verdict == "pass",
            verdict=verdict,
            detail={
                "candidate": round(mean_c, 5),
                "baseline": round(base_mean, 5) if base_mean is not None else None,
                "ratio": round(mean_c / base_mean, 4) if base_mean else None,
                "extra": extra,
                "mean_c": round(mean_c, 6),
                "max_c": round(max_c, 6),
                "n": len(values),
            },
        )


class RewardAucCheck(Check):
    """reward: mean(c)/mean(b) over the common range, 5% floor."""

    name = "auc"
    floor = 0.95

    def evaluate(self, spec, series, curves):
        cand = [v for v in series if v == v]
        base = [v for v in (curves.get("raw_reward") or []) if v == v]
        n = min(len(cand), len(base))
        if n < 1:
            return None
        cand, base = cand[:n], base[:n]
        auc_c = _mean(cand)
        auc_b = _mean(base)
        ratio = auc_c / auc_b if auc_b else 0.0
        if ratio < self.floor:
            verdict, note = "fail", f"R < {self.floor}"
        else:
            verdict, note = "pass", f"R >= {self.floor}"
        extra = f"mean ratio={ratio:.3f} ({note})"
        return _ratio_result(spec, cand, base, ratio, verdict, extra, n=n)


CHECKS = {
    "mean_ratio": MeanRatioCheck(),
    "gate": AbsDiffGateCheck(),
    "auc": RewardAucCheck(),
}
