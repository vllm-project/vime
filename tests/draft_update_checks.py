"""Post-run draft-update evidence checks for the external-draft NPU smokes.

The smoke drivers only assert that the ray job exits 0 ("Job succeeded" in
the log). Everything the external-draft loop is supposed to do — train a
new draft every round, publish it into the live engine, and keep the next
rollout on a healthy draft — is visible only in the job log, so this module
captures that log and checks the recorded evidence.

The log must be captured at the file-descriptor level: the job is submitted
through ``vime.utils.misc.exec_command``, which runs ``subprocess.run`` with
``capture_output=False``, so the job writes straight to this process's fd 1
and 2 and ``contextlib.redirect_stdout`` never sees it.
"""

from __future__ import annotations

import ast
import contextlib
import os
import re
import subprocess
import sys
from pathlib import Path

_DRAFT_TRAIN_MARKER = "External Draft training: "
_SPEC_ACCEPT_KEY = "rollout/spec_accept_length"
_POST_LINE_RE = re.compile(r'"POST (/[\w]+) HTTP/[\d.]+" (\d{3})')
_ROLLOUT_PERF_RE = re.compile(r"perf \d+: (\{.*\})\s*$")

# Only the draft session uses start_draft_weight_update; the update/finish
# endpoints are shared with the target weight-update session.
_DRAFT_CHAIN = ("/start_draft_weight_update", "/update_weights", "/finish_weight_update")

_DRAFT_SNAPSHOT_FINGERPRINT_MARKER = "External Draft publish fingerprint: "
_DRAFT_ENGINE_FINGERPRINT_MARKER = "External Draft engine fingerprint: "
_MOMENT_KEYS = ("count", "bit_sum", "bit_sq_sum")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


@contextlib.contextmanager
def tee_output(log_path):
    """Mirror this process's fd 1 and 2 into ``log_path`` while it runs.

    Console output keeps streaming through ``tee``, so long smokes remain
    watchable. Descriptor-level capture is required because the submitted
    ray job inherits fd 1/2 directly.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tee = subprocess.Popen(["tee", str(log_path)], stdin=subprocess.PIPE)
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    pipe = tee.stdin.fileno()
    os.dup2(pipe, 1)
    os.dup2(pipe, 2)
    try:
        yield log_path
    finally:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        tee.stdin.close()
        tee.wait()


def check_draft_update_evidence(
    log_path,
    *,
    num_rollouts,
    min_accept_length,
    last_round_ratio=0.7,
    require_draft_weight_fingerprint=False,
):
    """Assert the log shows the next rollout really used the updated draft.

    Review ask: "checking that the next rollout uses the updated Draft".
    All conditions are against the captured job log:

    1. one draft training per rollout, ``draft_version`` incrementing
       1..num_rollouts (a silently skipped round fails here);
    2. one complete draft publish session per rollout: the draft-only
       start_draft_weight_update -> update_weights -> finish_weight_update
       chain, every link answering 200;
    3. every round's rollout spec_accept_length >= min_accept_length —
       the acceptance-collapse failure mode leaves job exit, publishing
       and train metrics green, so this floor is the actual detector;
    4. last round >= first round * last_round_ratio (slow-drift guard);
    5. when ``require_draft_weight_fingerprint`` is set, the engine worker's
       live draft-model fingerprint after every publish equals the trainer's
       published snapshot fingerprint (TP-sharded weights summed across ranks,
       replicated weights checked per rank, derived fused-KV buffers in sync);
    6. the engine keeps that updated fingerprint through the following
       rollout and changes it on the next publish (the next rollout really
       runs on the updated draft weights, not the original checkpoint).
    """
    with open(log_path, errors="replace") as handle:
        lines = handle.read().splitlines()
    errors = []

    train_events = _draft_train_events(lines)
    versions = [event["draft_version"] for event in train_events]
    expected_versions = list(range(1, num_rollouts + 1))
    if versions != expected_versions:
        errors.append(
            "condition 1 (draft trained every round): expected draft_version"
            f" sequence {expected_versions}, got {versions}"
        )

    sessions = _draft_publish_sessions(_post_events(lines))
    broken = [
        session
        for session in sessions
        if [endpoint for endpoint, _ in session] != list(_DRAFT_CHAIN) or any(status != 200 for _, status in session)
    ]
    if len(sessions) != num_rollouts or broken:
        described = " ".join(
            "[" + " ".join(f"{endpoint}:{status}" for endpoint, status in session) + "]" for session in sessions
        )
        errors.append(
            f"condition 2 (draft publish session all-200): expected"
            f" {num_rollouts} sessions of {list(_DRAFT_CHAIN)}, got"
            f" {len(sessions)}: {described or 'none'}"
        )

    accept = _rollout_accept_lengths(lines)
    if len(accept) != num_rollouts:
        errors.append(
            "condition 3 (per-round acceptance floor): expected"
            f" {num_rollouts} rollout metrics lines, got {len(accept)}"
        )
    below = [round(value, 3) for value in accept if value < min_accept_length]
    if below:
        errors.append(
            f"condition 3 (per-round acceptance floor): rounds below"
            f" {min_accept_length}: {below}, all rounds:"
            f" {[round(value, 3) for value in accept]}"
        )
    if accept and accept[-1] < accept[0] * last_round_ratio:
        errors.append(
            f"condition 4 (no slow degradation): last round {accept[-1]:.3f}"
            f" < first round {accept[0]:.3f} x {last_round_ratio}"
        )

    if require_draft_weight_fingerprint:
        errors.extend(_draft_weight_fingerprint_errors(lines, num_rollouts))

    summary = (
        f"draft_versions={versions} draft_sessions={len(sessions)}"
        f" spec_accept_length={[round(value, 3) for value in accept]}"
    )
    if require_draft_weight_fingerprint:
        summary += " draft_weight_fingerprint_verified=1"
    if errors:
        raise AssertionError(
            "post-run draft-update evidence check failed:\n  - "
            + "\n  - ".join(errors)
            + f"\n  evidence: {summary}\n  log: {log_path}"
        )
    print(f"[draft-update-check] OK: {summary}")


def _draft_train_events(lines):
    """Parsed payloads of the per-round "External Draft training" log lines."""
    events = []
    for line in lines:
        _, separator, payload = line.partition(_DRAFT_TRAIN_MARKER)
        if not separator:
            continue
        try:
            data = ast.literal_eval(payload.strip())
        except (ValueError, SyntaxError):
            continue
        if isinstance(data, dict) and "draft_version" in data:
            events.append(data)
    return events


def _post_events(lines):
    """(endpoint, status) pairs of the engine's POST access-log lines, in order."""
    events = []
    for line in lines:
        match = _POST_LINE_RE.search(line)
        if match:
            events.append((match.group(1), int(match.group(2))))
    return events


def _draft_publish_sessions(post_events):
    """Group draft publish chains: start_draft -> update -> finish, in order.

    A draft session is exactly three consecutive POSTs (see _DRAFT_CHAIN);
    a session cut short by a crash yields a short or mismatched group.
    """
    sessions = []
    index = 0
    while index < len(post_events):
        if post_events[index][0] == _DRAFT_CHAIN[0]:
            sessions.append(post_events[index : index + 3])
            index += 3
        else:
            index += 1
    return sessions


def _rollout_accept_lengths(lines):
    """Per-round rollout spec_accept_length values, in rollout order.

    Two loggers emit "perf N: {...}" lines (rollout_metrics from the
    RolloutManager, train_metric_utils from the train actor); only the
    rollout one carries the spec acceptance keys.
    """
    values = []
    for line in lines:
        if _SPEC_ACCEPT_KEY not in line:
            continue
        match = _ROLLOUT_PERF_RE.search(line)
        if match is None:
            continue
        try:
            data = ast.literal_eval(match.group(1))
        except (ValueError, SyntaxError):
            continue
        if isinstance(data, dict) and _SPEC_ACCEPT_KEY in data:
            values.append(float(data[_SPEC_ACCEPT_KEY]))
    return values


def _marker_payloads(lines, marker):
    events = []
    for index, line in enumerate(lines):
        cleaned = _ANSI_RE.sub("", line)
        _, separator, payload = cleaned.partition(marker)
        if not separator:
            continue
        try:
            data = ast.literal_eval(payload.strip())
        except (ValueError, SyntaxError):
            continue
        if isinstance(data, dict):
            events.append((index, data))
    return events


def _valid_moments(value):
    return (
        isinstance(value, dict)
        and set(value) == set(_MOMENT_KEYS)
        and all(type(value[key]) is int for key in _MOMENT_KEYS)
        and value["count"] >= 0
        and value["bit_sq_sum"] >= 0
    )


def _add_moments(left, right):
    return {key: left[key] + right[key] for key in _MOMENT_KEYS}


def _sum_engine_moments(rank_events, field):
    total = {key: 0 for key in _MOMENT_KEYS}
    for event in rank_events.values():
        total = _add_moments(total, event["data"][field])
    return total


def _rollout_accept_events(lines):
    events = []
    for index, line in enumerate(lines):
        if _SPEC_ACCEPT_KEY not in line:
            continue
        match = _ROLLOUT_PERF_RE.search(line)
        if match is None:
            continue
        try:
            data = ast.literal_eval(match.group(1))
        except (ValueError, SyntaxError):
            continue
        if isinstance(data, dict) and _SPEC_ACCEPT_KEY in data:
            events.append((index, float(data[_SPEC_ACCEPT_KEY])))
    return events


def _parse_snapshot_fingerprints(lines):
    snapshots = {}
    errors = []
    for _, data in _marker_payloads(lines, _DRAFT_SNAPSHOT_FINGERPRINT_MARKER):
        try:
            version = int(data.get("draft_version"))
        except (TypeError, ValueError):
            errors.append(f"invalid draft_version in snapshot fingerprint: {data!r}")
            continue
        if data.get("algorithm") != "dflash2":
            errors.append(f"snapshot fingerprint for version {version} is not dflash2: {data.get('algorithm')!r}")
            continue
        if not (_valid_moments(data.get("sharded")) and _valid_moments(data.get("replicated"))):
            errors.append(f"snapshot fingerprint for version {version} has invalid moments")
            continue
        if version in snapshots:
            errors.append(f"duplicate snapshot fingerprint for version {version}")
            continue
        snapshots[version] = {"sharded": data["sharded"], "replicated": data["replicated"]}
    return snapshots, errors


def _parse_engine_fingerprints(lines):
    groups = {}
    tp_sizes = set()
    errors = []
    for index, data in _marker_payloads(lines, _DRAFT_ENGINE_FINGERPRINT_MARKER):
        seq = data.get("seq")
        tp_rank = data.get("tp_rank")
        tp_size = data.get("tp_size")
        phase = data.get("phase")
        if (
            type(seq) is not int
            or type(tp_rank) is not int
            or type(tp_size) is not int
            or tp_size < 1
            or tp_rank < 0
            or tp_rank >= tp_size
            or phase not in ("start", "finish")
        ):
            errors.append(f"invalid engine fingerprint header: {data!r}")
            continue
        if not all(_valid_moments(data.get(field)) for field in ("sharded", "replicated")):
            errors.append(f"engine fingerprint seq={seq} {phase} rank={tp_rank} has invalid moments")
            continue
        if not isinstance(data.get("derived_consistent"), bool):
            errors.append(f"engine fingerprint seq={seq} {phase} rank={tp_rank} has invalid derived_consistent")
            continue
        if phase == "finish" and type(data.get("derived_storage_stable")) is not bool:
            errors.append(f"engine fingerprint seq={seq} finish rank={tp_rank} has invalid derived_storage_stable")
            continue
        tp_sizes.add(tp_size)
        rank_events = groups.setdefault((seq, phase), {})
        if tp_rank in rank_events:
            errors.append(f"duplicate engine fingerprint seq={seq} {phase} rank={tp_rank}")
            continue
        rank_events[tp_rank] = {"index": index, "data": data}
    if len(tp_sizes) > 1:
        errors.append(f"engine fingerprint reports inconsistent tp_size values: {sorted(tp_sizes)}")
    return groups, next(iter(tp_sizes)) if tp_sizes else None, errors


def _draft_weight_fingerprint_errors(lines, num_rollouts):
    errors = []
    snapshots, snapshot_errors = _parse_snapshot_fingerprints(lines)
    errors.extend(f"condition 5 (snapshot fingerprint): {error}" for error in snapshot_errors)
    expected_versions = list(range(1, num_rollouts + 1))
    if list(sorted(snapshots)) != expected_versions:
        errors.append(
            "condition 5 (snapshot fingerprint): expected draft_versions"
            f" {expected_versions}, got {sorted(snapshots)}"
        )

    groups, tp_size, engine_errors = _parse_engine_fingerprints(lines)
    errors.extend(f"condition 5 (engine fingerprint): {error}" for error in engine_errors)
    if tp_size is None:
        errors.append("condition 5 (engine fingerprint): no engine draft-weight fingerprint evidence found")
    unexpected_seqs = sorted({seq for seq, _ in groups} - set(expected_versions))
    if unexpected_seqs:
        errors.append(f"condition 5 (engine fingerprint): unexpected publish seq values {unexpected_seqs}")

    aggregates = {}
    for seq in expected_versions:
        snapshot = snapshots.get(seq)
        for phase in ("start", "finish"):
            rank_events = groups.get((seq, phase), {})
            if tp_size is not None and set(rank_events) != set(range(tp_size)):
                errors.append(
                    f"condition 5 (engine fingerprint): seq={seq} {phase} expected ranks"
                    f" 0..{tp_size - 1}, got {sorted(rank_events)}"
                )
                continue
            if snapshot is None or tp_size is None:
                continue
            sharded = _sum_engine_moments(rank_events, "sharded")
            if phase == "finish":
                if sharded != snapshot["sharded"]:
                    errors.append(
                        f"condition 5 (engine fingerprint): seq={seq} finish sharded moments"
                        f" {sharded} != published snapshot {snapshot['sharded']}"
                    )
            elif sharded["count"] != snapshot["sharded"]["count"]:
                errors.append(
                    f"condition 5 (engine fingerprint): seq={seq} start sharded count"
                    f" {sharded['count']} != published snapshot {snapshot['sharded']['count']}"
                )
            for tp_rank, event in sorted(rank_events.items()):
                replicated = event["data"]["replicated"]
                if phase == "finish":
                    if replicated != snapshot["replicated"]:
                        errors.append(
                            f"condition 5 (engine fingerprint): seq={seq} finish rank={tp_rank}"
                            f" replicated moments {replicated} != published snapshot {snapshot['replicated']}"
                        )
                elif replicated["count"] != snapshot["replicated"]["count"]:
                    errors.append(
                        f"condition 5 (engine fingerprint): seq={seq} start rank={tp_rank}"
                        f" replicated count {replicated['count']} != published snapshot"
                        f" {snapshot['replicated']['count']}"
                    )
                if event["data"]["derived_consistent"] is not True:
                    errors.append(
                        f"condition 5 (derived buffers): seq={seq} {phase} rank={tp_rank}"
                        " fused-KV derived buffers are not in sync with the loaded weights"
                    )
                if phase == "finish" and event["data"].get("derived_storage_stable") is not True:
                    errors.append(
                        f"condition 5 (derived buffers): seq={seq} finish rank={tp_rank}"
                        " derived buffer storage changed during the update"
                    )
            aggregates[(seq, phase)] = {
                "sharded": sharded,
                "replicated": {rank: event["data"]["replicated"] for rank, event in rank_events.items()},
                "indices": [event["index"] for event in rank_events.values()],
            }

    for seq in expected_versions:
        start = aggregates.get((seq, "start"))
        finish = aggregates.get((seq, "finish"))
        if start is None or finish is None:
            continue
        if start["sharded"] == finish["sharded"] and start["replicated"] == finish["replicated"]:
            errors.append(
                f"condition 5 (draft update changed weights): seq={seq} draft weights"
                " did not change across the publish session"
            )

    rollout_events = _rollout_accept_events(lines)
    for seq in expected_versions[:-1]:
        finish = aggregates.get((seq, "finish"))
        next_start = aggregates.get((seq + 1, "start"))
        if finish is None or next_start is None:
            continue
        if finish["sharded"] != next_start["sharded"] or finish["replicated"] != next_start["replicated"]:
            errors.append(
                f"condition 6 (updated draft persists into next rollout): seq={seq}"
                " finish fingerprint != seq"
                f"={seq + 1} start fingerprint"
            )
        if len(rollout_events) > seq:
            rollout_index = rollout_events[seq][0]
            last_finish_index = max(finish["indices"])
            first_next_start_index = min(next_start["indices"])
            if not (last_finish_index < rollout_index < first_next_start_index):
                errors.append(
                    f"condition 6 (updated draft used in next rollout): rollout {seq + 1}"
                    f" log at line {rollout_index} is not between publish seq={seq}"
                    f" finish (line {last_finish_index}) and next publish start (line {first_next_start_index})"
                )
    return errors
