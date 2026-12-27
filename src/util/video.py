"""Random access to video frames by time."""
from collections import OrderedDict


class RandomAccessVideoReader:
    """
    Lets you access frames in the file by time in any order.
    Works with a small LRU cache for video frames.
    Will reopen and re-read the entire
    video from the start if you request an older frame that isn't in the cache.
    """
    def __init__(self, video_path, max_size=10, sw_decode=False):
        self.video_path = video_path
        self.max_size = max_size
        self.cache = OrderedDict()  # frame_index -> (frame, time)
        self.next_frame_index = 0   # next frame we haven't read yet
        self.use_pyav = sw_decode

        if self.use_pyav:
            try:
                import av
            except ImportError:
                raise ImportError("Please install PyAV: pip install av")
            self.av = av
            self._open_pyav()
        else:
            try:
                import cv2
            except ImportError:
                raise ImportError("Please install OpenCV: pip install opencv-python")
            self.cv2 = cv2
            self.cap = self.cv2.VideoCapture(video_path)
            self.fps = self.cap.get(self.cv2.CAP_PROP_FPS)

    def _open_pyav(self):
        """Open container and prepare PyAV decoder"""
        self.container = self.av.open(self.video_path, options={"hwaccel": "none"})
        self.video_stream = next(s for s in self.container.streams if s.type == 'video')
        # compute fps from stream average_rate
        rate = self.video_stream.average_rate
        self.fps = float(rate) if rate else None
        self.frame_iter = self.container.decode(video=self.video_stream.index)
        self.first_pts = None

    def _read_reset(self):
        """Reset decoder and cache"""
        self.next_frame_index = 0
        self.cache.clear()
        if self.use_pyav:
            # close old and reopen
            try:
                self.container.close()
            except Exception:
                pass
            self._open_pyav()
        else:
            self.cap.release()
            self.cap = self.cv2.VideoCapture(self.video_path)

    def _read_forward_until(self, frame_index):
        """
        Read frames up to 'frame_index' (inclusive), storing in cache.
        """
        n_read = 0
        while self.next_frame_index <= frame_index:
            if self.use_pyav:
                try:
                    frame = next(self.frame_iter)
                    # record first PTS for time zero
                    if self.next_frame_index == 0:
                        self.first_pts = frame.pts * frame.time_base
                    frame_time = frame.pts * frame.time_base - self.first_pts
                    # convert to BGR NumPy array
                    img = frame.to_ndarray(format='bgr24')
                    success = True
                    frame = img
                except StopIteration:
                    success = False
            else:
                success, frame = self.cap.read()
                frame_time = self.next_frame_index / self.fps

            if not success:
                return n_read

            # cache and evict LRU
            self.cache[self.next_frame_index] = (frame, frame_time)
            if len(self.cache) > self.max_size:
                self.cache.popitem(last=False)
            self.next_frame_index += 1
            n_read += 1
        return n_read

    def get_frame_at_time(self, frame_time):

        assert frame_time >= 0, "negative frame time"
        if frame_time == 0:
            return self.get_frame_at_index(0)
        while True:
            if self.cache:
                times = [t for (_, t) in self.cache.values()]
                if frame_time >= min(times) and frame_time <= max(times):
                    index = min(self.cache, key=lambda i: abs(self.cache[i][1] - frame_time))
                    return self.get_frame_at_index(index)
            if not self.cache or frame_time < min(times):
                self._read_reset()
            if self._read_forward_until(self.next_frame_index + 1) == 0:
                print(f"get_frame_at_time: time {frame_time} beyond end of file?")
                break
        return self.get_frame_at_index(self.next_frame_index)

    def get_frame_at_index(self, frame_index):

        if frame_index in self.cache:
            frame, frame_time = self.cache.pop(frame_index)
            self.cache[frame_index] = (frame, frame_time)
            return frame, frame_time
        if frame_index < self.next_frame_index:
            self._read_reset()
        self._read_forward_until(frame_index)
        if frame_index in self.cache:
            frame, frame_time = self.cache.pop(frame_index)
            self.cache[frame_index] = (frame, frame_time)
            return frame, frame_time
        return None, None
