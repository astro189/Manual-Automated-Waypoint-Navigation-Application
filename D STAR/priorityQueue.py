import heapq


class PriorityQueue:
    """Min-heap priority queue supporting O(1) lazy-deletion updates/removals for D* Lite."""

    def __init__(self):
        self.elements = []
        self.elements_track = {}
        self._counter = 0

    def _prune(self):
        """Discard stale/removed entries from the top of the heap."""
        while self.elements:
            priority, _, value = self.elements[0]
            if value not in self.elements_track or self.elements_track[value] != priority:
                heapq.heappop(self.elements)
            else:
                break

    def insert(self, value, priority):
        self._counter += 1
        self.elements_track[value] = priority
        heapq.heappush(self.elements, (priority, self._counter, value))

    def top(self):
        self._prune()
        if not self.elements:
            raise IndexError("top() called on an empty PriorityQueue")
        return self.elements[0][2]

    def top_key(self):
        self._prune()
        if not self.elements:
            return [float("inf"), float("inf")]
        return self.elements[0][0]

    def update(self, value, priority):
        self.insert(value, priority)

    def remove(self, value, priority=None):
        if value in self.elements_track:
            self.elements_track.pop(value)

    def empty(self):
        self.elements.clear()
        self.elements_track.clear()

    def is_empty(self):
        self._prune()
        return len(self.elements_track) == 0

    def __contains__(self, value):
        return value in self.elements_track

    def __len__(self):
        return len(self.elements_track)
