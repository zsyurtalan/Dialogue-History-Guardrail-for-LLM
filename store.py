#diyalog geçmişi tutma
from collections import defaultdict, deque

class SessionStore:
    def __init__(self, max_turns: int = 8):
        self.data = defaultdict(lambda: deque(maxlen=max_turns * 2))

    def add(self, session_id: str, role: str, msg: str):
        self.data[session_id].append((role, msg))

    def get(self, session_id: str):
        return list(self.data[session_id])
