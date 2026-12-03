import unittest
from types import SimpleNamespace

from interface.playback import HistoryStore, PlaybackTimeline


class PlaybackTests(unittest.TestCase):
    def test_timeline_only_moves_forward_when_history_is_appended(self):
        timeline = PlaybackTimeline(recording=True)
        timeline.append(0)
        timeline.append(1)
        timeline.pause()
        timeline.seek(0)
        timeline.append(2)
        self.assertEqual(timeline.cursor, 0)
        self.assertEqual(timeline.high_water, 2)
        self.assertEqual(timeline.seek(99), 2)

    def test_timeline_follows_head_until_scrubbed(self):
        timeline = PlaybackTimeline(recording=True)
        timeline.append(0)
        timeline.append(1)
        self.assertEqual(timeline.cursor, 1)
        timeline.pause()
        timeline.seek(0)
        timeline.play()
        self.assertTrue(timeline.playing)

    def test_history_store_retains_old_snapshots(self):
        store = HistoryStore(memory_limit=1)
        try:
            for index in range(3):
                store.append(SimpleNamespace(timestamp_s=float(index)), index)
            self.assertEqual(store.metadata(0).source_frame, 0)
            self.assertEqual(store.get(0).timestamp_s, 0.0)
            self.assertEqual(store.get(2).timestamp_s, 2.0)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
