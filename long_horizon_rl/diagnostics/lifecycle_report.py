"""Join rollout, replay decisions and learner consumption by native prompt UID."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


def percentiles(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    return {
        f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 95, 99)
    }


def summarize(events, gpu_hours=None):
    partitions = {
        row["group_uid"]: row["partition"]
        for row in events
        if "group_uid" in row and "partition" in row
    }
    groups = defaultdict(lambda: {"attempts": defaultdict(dict)})
    stages = defaultdict(list)
    updates = []
    funnel = Counter()
    intervals = defaultdict(list)
    for event in sorted(events, key=lambda row: row["time"]):
        kind = event["event"]
        funnel[kind] += 1
        if "group_uid" in event:
            uid = event["group_uid"]
            group = groups[(event.get("partition", partitions.get(uid, "train")), uid)]
            if "trajectory_uid" in event:
                group["attempts"][event["trajectory_uid"]][kind] = event
            else:
                group[kind] = event
        if kind.startswith("learner_stage_"):
            stages[(event["step"], event["trigger"])].append(event)
            if kind == "learner_stage_finished":
                intervals[event["stage"]].append(event["seconds"])
        if kind == "actor_consumed":
            updates.append(event)
            for uid in event["lineage"]["native_prompt_uids"]:
                groups[("train", uid)]["consumed"] = {
                    "step": event["step"],
                    "trigger": event["trigger"],
                    "time": event["time"],
                }

    for group in groups.values():
        for label, start, end in (
            ("dispatch_to_start", "group_dispatched", "group_started"),
            ("group_rollout", "group_started", "group_ready"),
            ("ready_to_admission", "group_ready", "group_admitted"),
            ("ready_to_consumption", "group_ready", "consumed"),
        ):
            if start in group and end in group:
                duration = group[end]["time"] - group[start]["time"]
                if duration >= 0:
                    intervals[label].append(duration)
        selected = set(group.get("group_ready", {}).get("selected", ()))
        terminal = []
        for uid, attempt in group["attempts"].items():
            attempt["selected"] = uid in selected
            finish = attempt.get("attempt_finished", {})
            if finish:
                terminal.append(finish["time"])
                funnel[f"attempt_{finish['status']}"] += 1
                if (finish.get("assessment") or {}).get("reward_valid"):
                    funnel["attempt_valid_timeout_score"] += 1
            if "attempt_started" in attempt and finish:
                intervals["attempt_wall"].append(
                    finish["time"] - attempt["attempt_started"]["time"]
                )
            for phase, seconds in (
                attempt.get("attempt_work", {}).get("timings", {}).items()
            ):
                if phase != "sampled_tokens":
                    intervals[phase].append(seconds)
        for reason in group.get("group_dropped", {}).get("reasons", ()):
            funnel[f"dropped_{reason}"] += 1
        if terminal and "group_ready" in group:
            duration = group["group_ready"]["time"] - max(terminal)
            if duration >= 0:
                intervals["attempts_settled_to_ready"].append(duration)

    for update in updates:
        update_stages = stages[(update["step"], update["trigger"])]
        update["stages"] = update_stages
        ready = [
            groups[("train", uid)]["group_ready"]["time"]
            for uid in update["lineage"]["native_prompt_uids"]
            if "group_ready" in groups[("train", uid)]
        ]
        if ready:
            update["ready_span_seconds"] = max(ready) - min(ready)
            intervals["update_group_ready_span"].append(update["ready_span_seconds"])
            starts = [
                row["time"]
                for row in update_stages
                if row["event"] == "learner_stage_started"
                and row["stage"] in ("update_actor", "stream_backward")
            ]
            if starts:
                update["first_ready_to_actor_seconds"] = min(starts) - min(ready)
    trajectories = sum(update["lineage"]["policy_trajectories"] for update in updates)
    tokens = sum(update["lineage"]["policy_tokens"] for update in updates)
    throughput = {"policy_trajectories": trajectories, "policy_tokens": tokens}
    if gpu_hours is not None:
        if not math.isfinite(gpu_hours) or gpu_hours <= 0:
            raise ValueError("allocated GPU-hours must be positive and finite")
        throughput.update(
            allocated_gpu_hours=gpu_hours,
            trajectories_per_gpu_hour=trajectories / gpu_hours,
            tokens_per_gpu_hour=tokens / gpu_hours,
        )
    return {
        "funnel": dict(funnel),
        "seconds": {stage: percentiles(values) for stage, values in intervals.items()},
        "throughput": throughput,
        "groups": [
            {"partition": partition, "group_uid": uid, **group}
            for (partition, uid), group in sorted(groups.items())
        ],
        "updates": updates,
        "queue_depth": [row for row in events if row["event"] == "queue_depth"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline_dir", type=Path)
    parser.add_argument("--gpu-hours", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    events = [
        json.loads(line)
        for path in sorted(args.timeline_dir.glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not events:
        parser.error("no lifecycle journal events")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summarize(events, args.gpu_hours), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
