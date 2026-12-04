"""Background compute worker with a one-snapshot handoff."""

from threading import Condition, Event, Lock, Thread

from compute.module.latest_camera_feed import FeedPaused, LatestCameraFeed

from .playback import HistoryStore


class ComputeWorker:
    def __init__(self, runtime, camera_feed_class, camera_config, recording=False):
        self.runtime = runtime
        self.camera_feed_class = camera_feed_class
        self.camera_config = camera_config
        self.recording = bool(recording)
        self._latest = None
        self._latest_index = -1
        self._lock = Lock()
        self._stop = Event()
        self._control = Condition()
        self._pause_requested = False
        self._step_requested = False
        self._paused = False
        self._active_feed = None
        self.history = HistoryStore() if self.recording else None
        self.error = None
        self.finished = False
        self._thread = Thread(target=self._run, name="compute-runtime", daemon=True)

    def start(self):
        self._thread.start()

    def _run(self):
        try:
            with LatestCameraFeed(self.camera_feed_class, self.camera_config) as feed:
                with self._control:
                    self._active_feed = feed
                while not self._stop.is_set():
                    with self._control:
                        while (self._pause_requested and not self._step_requested and
                               not self._stop.is_set()):
                            self._paused = True
                            self._control.notify_all()
                            self._control.wait(timeout=0.25)
                        stepping = self._step_requested
                        self._step_requested = False
                        self._paused = False
                    if self._stop.is_set():
                        break
                    try:
                        with self.runtime.benchmark.measure("capture"):
                            left, right, timestamp_s = feed.read()
                    except FeedPaused:
                        continue
                    snapshot = self.runtime.process(
                        left, right, timestamp_s, source_frame=feed.source_frame)
                    metadata = None
                    if self.history is not None:
                        metadata = self.history.append(snapshot, feed.source_frame)
                    with self._lock:
                        self._latest = snapshot
                        self._latest_index = -1 if metadata is None else metadata.index
                    if stepping:
                        with self._control:
                            self._pause_requested = True
                            self._control.notify_all()
                        feed.pause()
        except RuntimeError as error:
            if (str(error) != "End of stereo recording" and
                    not self._stop.is_set()):
                self.error = error
        except Exception as error:
            if not self._stop.is_set():
                self.error = error
        finally:
            with self._control:
                self._active_feed = None
                self._paused = False
                self._control.notify_all()
            self.finished = True

    def latest(self):
        with self._lock:
            snapshot = self._latest
            self._latest = None
            return snapshot

    def latest_record(self):
        with self._lock:
            snapshot = self._latest
            index = self._latest_index
            self._latest = None
            self._latest_index = -1
            return index, snapshot

    def history_size(self):
        return 0 if self.history is None else len(self.history)

    def history_snapshot(self, index):
        if self.history is None:
            raise RuntimeError("history is available only for recordings")
        return self.history.get(index)

    def history_metadata(self, index):
        if self.history is None:
            raise RuntimeError("history is available only for recordings")
        return self.history.metadata(index)

    def request_diagnostic_case(self, output_dir=None):
        """Queue an opt-in case export in the compute thread."""
        return self.runtime.request_diagnostic_case(output_dir)

    def pop_diagnostic_case_result(self):
        return self.runtime.pop_diagnostic_case_result()

    def pause(self):
        if not self.recording:
            return
        with self._control:
            self._pause_requested = True
            feed = self._active_feed
            self._control.notify_all()
        if feed is not None:
            feed.pause()

    def resume(self):
        if not self.recording:
            return
        with self._control:
            self._pause_requested = False
            self._step_requested = False
            feed = self._active_feed
            self._control.notify_all()
        if feed is not None:
            feed.resume()

    def step(self):
        """Process exactly one more recording frame, then pause again."""
        if not self.recording or self.finished:
            return
        with self._control:
            self._pause_requested = True
            self._step_requested = True
            feed = self._active_feed
            self._control.notify_all()
        if feed is not None:
            feed.resume()

    @property
    def paused(self):
        with self._control:
            return self._pause_requested or self._paused

    def stop(self):
        self._stop.set()
        with self._control:
            self._pause_requested = False
            self._step_requested = False
            feed = self._active_feed
            self._control.notify_all()
        if feed is not None:
            feed.resume()
        self._thread.join(timeout=2.0)
        if self.history is not None:
            self.history.close()
