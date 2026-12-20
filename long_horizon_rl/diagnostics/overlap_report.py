"""Align explicit actor stage wall times with node-wide GPU samples."""

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def stage_intervals(log):
    pending, intervals = {}, []
    pattern = re.compile(
        r"LONG_HORIZON_STAGE (start|end) step=(\d+) stage=(\w+).*?wall_time=([\d.]+)"
    )
    for match in pattern.finditer(log):
        event, step, stage, stamp = match.groups()
        key = (int(step), stage)
        if event == "start":
            pending[key] = float(stamp)
        elif key in pending:
            start = pending.pop(key)
            end = float(stamp)
            if end < start:
                raise ValueError("stage clock moved backwards")
            intervals.append((key[0], stage, start, end))
    return intervals


def gpu_samples(path, timezone):
    samples = {}
    with Path(path).open() as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        columns = {
            name.split()[0]: name for name in (reader.fieldnames or ()) if name.strip()
        }
        required = ("timestamp", "index", "utilization.gpu")
        if any(name not in columns for name in required):
            raise ValueError("GPU CSV requires timestamp, index and utilization.gpu")
        for row in reader:
            values = [row[columns[name]] for name in required]
            if any(not value or not value.strip() for value in values):
                continue
            stamp, index, utilization = (value.strip() for value in values)
            when = (
                datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=ZoneInfo(timezone))
                .timestamp()
            )
            # A single nvidia-smi query can report sub-millisecond differences
            # between devices; group in one-second buckets and require all GPUs.
            bucket = int(when)
            samples.setdefault(bucket, {})[int(index)] = float(utilization.split()[0])
    return samples


def summarize(intervals, samples, trainer_index, gpu_count, threshold):
    trainer_indices = (
        {trainer_index} if isinstance(trainer_index, int) else set(trainer_index)
    )
    result = []
    for step, stage, start, end in intervals:
        if stage not in (
            "old_log_prob",
            "update_actor",
            "stream_backward",
            "stream_optimizer",
            "sync_weights",
        ):
            continue
        selected = [
            values
            for stamp, values in samples.items()
            if start <= stamp <= end
            and len(values) == gpu_count
            and trainer_indices <= values.keys()
        ]
        active = [
            values
            for values in selected
            if any(values[index] >= threshold for index in trainer_indices)
        ]
        rollout_active = [
            values
            for values in selected
            if any(
                value >= threshold
                for index, value in values.items()
                if index not in trainer_indices
            )
        ]
        overlap = sum(
            any(
                value >= threshold
                for index, value in values.items()
                if index not in trainer_indices
            )
            for values in active
        )
        result.append(
            {
                "step": step,
                "stage": stage,
                "seconds": end - start,
                "samples": len(selected),
                "trainer_active_samples": len(active),
                "rollout_active_samples": len(rollout_active),
                "trainer_active_device_samples": sum(
                    values[index] >= threshold
                    for values in selected
                    for index in trainer_indices
                ),
                "rollout_active_device_samples": sum(
                    value >= threshold
                    for values in selected
                    for index, value in values.items()
                    if index not in trainer_indices
                ),
                "overlap_samples": overlap,
                "overlap_fraction_of_trainer_active": (
                    overlap / len(active) if active else None
                ),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--gpu-csv", required=True)
    parser.add_argument("--gpu-timezone", required=True)
    parser.add_argument("--trainer-index", type=int, action="append", required=True)
    parser.add_argument("--gpu-count", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=20)
    parser.add_argument("--output")
    args = parser.parse_args()
    stages = stage_intervals(Path(args.log).read_text(errors="replace"))
    if not stages:
        raise SystemExit("No completed timestamped stages; overlap is unqualified")
    report = {
        "scope": "GPU activity during explicit scoring, actor and synchronization stages",
        "gpu_timezone": args.gpu_timezone,
        "trainer_index": (
            args.trainer_index[0] if len(args.trainer_index) == 1 else None
        ),
        "trainer_indices": args.trainer_index,
        "threshold_percent": args.threshold,
        "stages": summarize(
            stages,
            gpu_samples(args.gpu_csv, args.gpu_timezone),
            args.trainer_index,
            args.gpu_count,
            args.threshold,
        ),
    }
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(output)
    print(output)


if __name__ == "__main__":
    main()
