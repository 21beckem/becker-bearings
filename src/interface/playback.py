"""Playback timeline and history storage for recording sessions."""

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class HistoryMetadata:
    """Small, always-resident metadata for one processed frame."""

    index: int
    source_frame: int
    timestamp_s: float


class HistoryStore:
    """Keep complete immutable history without affecting capture timing.

    The backing store is deliberately separate from the capture loop.  It is
    currently memory-backed; the hot-cache shape leaves room for a later
    disk-backed implementation without changing the worker/UI contract.
    """

    def __init__(self, memory_limit=24):
        if memory_limit < 1:
            raise ValueError("memory_limit must be positive")
        self.memory_limit = int(memory_limit)
        self._metadata = []
        self._snapshots = []
        self._hot = OrderedDict()
        self._lock = Lock()
        self._closed = False

    def append(self, snapshot, source_frame=-1):
        with self._lock:
            if self._closed:
                raise RuntimeError("history store is closed")
            index = len(self._metadata)
            metadata = HistoryMetadata(index, int(source_frame),
                                       float(snapshot.timestamp_s))
            self._metadata.append(metadata)
            self._snapshots.append(snapshot)
            self._hot[index] = snapshot
            self._hot.move_to_end(index)
            self._trim_hot()
            return metadata

    def _trim_hot(self):
        while len(self._hot) > self.memory_limit:
            self._hot.popitem(last=False)

    def __len__(self):
        with self._lock:
            return len(self._metadata)

    def metadata(self, index):
        with self._lock:
            return self._metadata[int(index)]

    def get(self, index):
        index = int(index)
        with self._lock:
            if not 0 <= index < len(self._metadata):
                raise IndexError(index)
            snapshot = self._hot.get(index)
            if snapshot is not None:
                self._hot.move_to_end(index)
                return snapshot
            snapshot = self._snapshots[index]
            self._hot[index] = snapshot
            self._hot.move_to_end(index)
            self._trim_hot()
            return snapshot

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True


class PlaybackTimeline:
    """The display cursor and monotonic processed-frame high-water mark."""

    def __init__(self, recording=False):
        self.recording = bool(recording)
        self.playing = not self.recording
        self.cursor = -1
        self.high_water = -1
        self.finished = False

    @property
    def paused(self):
        return self.recording and not self.playing

    def append(self, index):
        index = int(index)
        if index < 0:
            raise ValueError("history index must be non-negative")
        if index <= self.high_water:
            return self.cursor
        was_at_head = self.cursor == self.high_water
        self.high_water = index
        if self.cursor < 0 or self.playing or was_at_head:
            self.cursor = index
        return self.cursor

    def seek(self, index):
        if not self.recording:
            return self.cursor
        self.cursor = max(-1, min(int(index), self.high_water))
        return self.cursor

    def pause(self):
        if self.recording:
            self.playing = False

    def play(self):
        if self.recording:
            self.playing = True

    def mark_finished(self):
        was_playing = self.playing
        self.finished = True
        if self.recording:
            self.playing = False
            if was_playing:
                self.cursor = self.high_water

