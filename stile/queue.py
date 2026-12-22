"""Who goes next. No network, GPU or clock in here: the time is always passed in.

The rules, in order:
1. If a reply called a tool, the turn is kept for a few seconds for the rest of that same
   question. Nobody else goes in between, not even the same person with another question.
2. The person served longest ago goes first, with their oldest request.
3. If that needs a model swap, someone who wants the loaded model may go first instead,
   until the one who needs the swap has waited `patience` seconds.
"""
from dataclasses import dataclass


@dataclass(eq=False)  # two tickets are only equal if they're the same ticket
class Ticket:
    person: str
    slot: str       # what has to be on the GPU for this request
    joined: float
    question: str = ""       # the same for every request that belongs to one question
    follow_up: bool = False  # carries on after a tool call


class Queue:
    def __init__(self, patience=45, hold=10):
        self.patience, self.hold = patience, hold
        self.waiting = []
        self.current = None
        self.started = 0.0
        self.served = {}        # person -> when their last turn started
        self.held = (None, 0)   # the ticket whose question is being kept a turn, and until when

    def join(self, ticket):
        self.waiting.append(ticket)

    def leave(self, ticket):
        if ticket in self.waiting:
            self.waiting.remove(ticket)

    def next(self, now, loaded):
        """The ticket that should start now, or None if everyone has to wait."""
        if self.current:
            return None
        if self.held[0] and now < self.held[1]:
            return self._kept()
        return self._pick(self.waiting, self.served, now, loaded)

    def _kept(self):
        """The request that carries on the question whose turn is being kept, if it's here yet."""
        held = self.held[0]
        return next((t for t in self.waiting if t.follow_up and t.person == held.person
                     and t.question == held.question), None)

    def _pick(self, waiting, served, now, loaded):
        first = {}  # each person's oldest request
        for t in waiting:
            first.setdefault(t.person, t)
        order = sorted(first.values(), key=lambda t: (served.get(t.person, float("-inf")), t.joined))
        if not order:
            return None
        best = order[0]
        if best.slot != loaded and now - best.joined < self.patience:
            return next((t for t in order if t.slot == loaded), best)
        return best

    def start(self, ticket, now):
        self.waiting.remove(ticket)
        self.current, self.started = ticket, now
        self.served[ticket.person] = now
        self.held = (None, 0)

    def finish(self, now, follow_up=False):
        """The current request is done. follow_up: its reply called a tool, so expect another."""
        if follow_up and self.current:
            self.held = (self.current, now + self.hold)
        self.current = None

    def ahead(self, ticket, now, loaded):
        """The tickets that will go before this one if nobody else joins, in order."""
        out = [self.current] if self.current else []
        waiting, served = list(self.waiting), dict(self.served)
        if not self.current and self.held[0] and now < self.held[1]:
            mine = self._kept()
            if mine is ticket:
                return out
            if mine:
                waiting.remove(mine)
                out.append(mine)
        later = max([now, *served.values()])
        while waiting:
            t = self._pick(waiting, served, now, loaded)
            if t is ticket:
                break
            waiting.remove(t)
            out.append(t)
            later += 1
            served[t.person], loaded = later, t.slot
        return out
