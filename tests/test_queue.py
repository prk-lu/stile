import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stile.queue import Queue, Ticket


class TestQueue(unittest.TestCase):
    def setUp(self):
        self.q = Queue(patience=45, hold=10)

    def join(self, person, slot="a", at=0, question="", follow_up=False):
        t = Ticket(person, slot, at, question, follow_up)
        self.q.join(t)
        return t

    def run_all(self, now=0, loaded="a"):
        order = []
        while self.q.waiting:
            t = self.q.next(now, loaded)
            self.q.start(t, now)
            order.append(t)
            loaded = t.slot
            now += 1
            self.q.finish(now)
        return order

    def test_one_at_a_time(self):
        a, b = self.join("ann"), self.join("bob", at=1)
        self.q.start(self.q.next(1, "a"), 1)
        self.assertIsNone(self.q.next(2, "a"))
        self.q.finish(3)
        self.assertIs(self.q.next(3, "a"), b)

    def test_many_messages_cant_block_someone(self):
        many = [self.join("ann", at=i / 10) for i in range(5)]
        b = self.join("bob", at=1)
        self.assertEqual(self.run_all(now=1)[:3], [many[0], b, many[1]])

    def test_loaded_model_goes_first_until_patience_runs_out(self):
        swap, same = self.join("ann", "b", 0), self.join("bob", "a", 5)
        self.assertIs(self.q.next(44, "a"), same)
        self.assertIs(self.q.next(45, "a"), swap)

    def test_nothing_to_jump_ahead_means_swap_now(self):
        swap = self.join("ann", "b", 0)
        self.assertIs(self.q.next(0, "a"), swap)

    def test_turn_is_kept_for_a_follow_up(self):
        a = self.join("ann", question="q1")
        self.q.start(a, 0)
        b = self.join("bob", at=1)
        other = self.join("ann", at=1, question="q2")  # her phone: same person, another question
        self.q.finish(2, follow_up=True)
        self.assertIsNone(self.q.next(3, "a"))
        more = self.join("ann", at=4, question="q1", follow_up=True)
        self.assertIs(self.q.next(4, "a"), more)
        self.assertEqual(self.q.ahead(more, 4, "a"), [])
        self.assertEqual(self.q.ahead(b, 4, "a"), [more])
        self.assertEqual(self.q.ahead(other, 4, "a"), [more, b])
        self.q.leave(more)
        self.assertIs(self.q.next(12, "a"), b)  # she didn't come back

    def test_ahead_matches_what_happens(self):
        for i, (who, slot) in enumerate([("ann", "a"), ("ann", "a"), ("bob", "b"), ("cat", "a"), ("bob", "a")]):
            self.join(who, slot, i / 10)
        places = {id(t): len(self.q.ahead(t, 1, "a")) for t in self.q.waiting}
        self.assertEqual([places[id(t)] for t in self.run_all(now=1)], [0, 1, 2, 3, 4])

    def test_leaving(self):
        a, b = self.join("ann"), self.join("bob", at=1)
        self.q.leave(a)
        self.q.leave(a)
        self.assertIs(self.q.next(1, "a"), b)


if __name__ == "__main__":
    unittest.main()
