"""Exact single-source shortest path solver (Python 3.13, stdlib only).

Entry for make.fun "Shortest Path Blitz: Fastest Solver Wins".

Reads one case from /input/<id>.in and writes the answers to
/output/<id>.out. Standard input is closed and standard output is not read.

Input format: first line "N M Q"; then M lines "u v w" (a directed edge
from u to v of weight w, 0 <= w <= 10^12); then Q lines "s t" (a query).
Output: Q lines, one per query in input order, the exact minimum total
weight from s to t, or -1 when t is unreachable from s. Answers are exact
integers (paths can total ~10^16, past what a float holds exactly).

Method: one Dijkstra run (binary heap) per distinct query source, with
queries grouped by source, duplicate (s, t) pairs answered once, and each
run stopping as soon as every target asked from that source is settled.
Edges are stored packed as one int per edge, (v << 40) | w, in per-node
lists (weights fit in 40 bits: w <= 10^12 < 2^40); distances live in one
shared array reset via a touched list, so a run costs O(reach), not O(N).
Zero-weight edges, self-loops, parallel edges and s == t (answer 0) are
all handled by plain Dijkstra semantics.
"""

import os
from heapq import heappop, heappush

INF = 1 << 62
MASK = (1 << 40) - 1


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    name = names[0]
    stem = name[:-3]
    with open(os.path.join(in_dir, name), "rb") as f:
        nums = list(map(int, f.read().split()))

    n = nums[0]
    m = nums[1]
    q = nums[2]

    # ---- Build adjacency: adj[u] holds packed ints (v << 40) | w. ----
    adj = [[] for _ in range(n)]
    idx = 3
    for _ in range(m):
        adj[nums[idx]].append((nums[idx + 1] << 40) | nums[idx + 2])
        idx += 3

    # ---- Group queries by source; dedupe targets per source. ----
    # by_source: s -> {t: [query indices asking s -> t]}
    by_source = {}
    idx = 3 + 3 * m
    for qi in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        src = by_source.get(s)
        if src is None:
            by_source[s] = {t: [qi]}
        else:
            lst = src.get(t)
            if lst is None:
                src[t] = [qi]
            else:
                lst.append(qi)

    ans = [0] * q
    dist = [INF] * n
    touched = []

    for s, targets in by_source.items():
        # s == t answers itself with 0; drop it from the pending set.
        self_qs = targets.pop(s, None)
        if self_qs is not None:
            for qi in self_qs:
                ans[qi] = 0
        if not targets:
            continue
        if not adj[s]:
            # Source has no outgoing edge: every remaining target is -1.
            for qs in targets.values():
                for qi in qs:
                    ans[qi] = -1
            continue

        remaining = len(targets)
        dist[s] = 0
        touched.append(s)
        heap = [(0, s)]
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            qs = targets.pop(u, None)
            if qs is not None:
                for qi in qs:
                    ans[qi] = d
                remaining -= 1
                if remaining == 0:
                    break
            for e in adj[u]:
                v = e >> 40
                nd = d + (e & MASK)
                if nd < dist[v]:
                    if dist[v] == INF:
                        touched.append(v)
                    dist[v] = nd
                    heappush(heap, (nd, v))
        # Anything never settled is unreachable.
        for qs in targets.values():
            for qi in qs:
                ans[qi] = -1
        # Reset only the nodes this run touched.
        for v in touched:
            dist[v] = INF
        del touched[:]

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(map(str, ans)) + "\n")


if __name__ == "__main__":
    main()
