"""Select a continuous visual initialization interval on the original clock."""
import math


class ReferenceTrackUnavailable(ValueError):
    """No interval meets the reference-camera coverage requirements."""


def select_interval(timestamps, max_gap, min_duration, required_tracks=(), imu_range=None):
    if not math.isfinite(max_gap) or max_gap <= 0 or not math.isfinite(min_duration) or min_duration <= 0:
        raise ValueError('Reference gap and minimum duration must be positive and finite')
    times = list(timestamps)
    if len(times) < 3 or any(not math.isfinite(t) for t in times):
        raise ValueError('Reference camera has too few finite observations')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Reference camera timestamps must be strictly increasing')
    intervals, start = [], times[0]
    for previous, current in zip(times, times[1:]):
        if current - previous > max_gap:
            intervals.append((start, previous))
            start = current
    intervals.append((start, times[-1]))
    if imu_range is not None:
        intervals = [(max(start, imu_range[0]), min(end, imu_range[1])) for start, end in intervals]
    intervals = [(start, end) for start, end in intervals
                 if all(sum(start <= t <= end for t in track) >= 3 for track in required_tracks)]
    if not intervals:
        raise ReferenceTrackUnavailable('No reference-camera interval contains enough observations from every camera')
    start, end = max(intervals, key=lambda pair: pair[1] - pair[0])
    if end - start < min_duration:
        raise ReferenceTrackUnavailable('No sufficiently long continuous reference-camera track; keep the target visible during transitions')
    return start, end


def select_reference_track(tracks, max_gap, min_duration, imu_range, allow_fallback=False):
    """Return the camera index and interval, keeping camera0 when it qualifies."""
    try:
        start, end = select_interval(tracks[0], max_gap, min_duration, tracks, imu_range)
        return 0, start, end
    except ReferenceTrackUnavailable:
        if not allow_fallback:
            raise
        candidates = []
        for index, timestamps in enumerate(tracks[1:], start=1):
            if len(timestamps) < 3:
                continue
            try:
                start, end = select_interval(timestamps, max_gap, min_duration, tracks, imu_range)
            except ReferenceTrackUnavailable:
                continue
            candidates.append((index, start, end))
        if not candidates:
            raise
        return max(candidates, key=lambda candidate: candidate[2] - candidate[1])
