from datetime import datetime, timedelta
import numpy as np
from math import isfinite

from .embeddings import Embedder, EmbeddingError
from .models import Issue, Release, Report, Ticket


def analyze(tickets: list[Ticket], releases: list[Release], embedder: Embedder, as_of: datetime, days: int = 14) -> Report:
    if not 1 <= days <= 90 or as_of.tzinfo is None:
        raise ValueError("Invalid window or analysis end timestamp")
    cutoff = as_of - timedelta(days=days)
    baseline = cutoff - timedelta(days=days)
    selected = sorted((t for t in tickets if baseline <= t.created_at < as_of), key=lambda t: (t.created_at, t.id))
    report = Report(as_of=as_of, window_days=days, tickets_analyzed=len(selected), embedding_mode=embedder.mode, issues=[])
    if not selected:
        return report
    vectors = embedder.embed([ticket.text for ticket in selected])
    try:
        valid_vectors = (
            len(vectors) == len(selected) and bool(vectors[0])
            and all(len(vector) == len(vectors[0])
                    and all(type(value) in (int, float) and isfinite(value) for value in vector)
                    for vector in vectors)
        )
    except (TypeError, OverflowError):
        valid_vectors = False
    if not valid_vectors:
        raise EmbeddingError("Invalid embedding dimensions or values")
    matrix = np.asarray(vectors, dtype=np.float64)
    scale = np.max(np.abs(matrix), axis=1, keepdims=True)
    matrix = matrix / np.where(scale > 0, scale, 1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.where(norms > 0, norms, 1)
    similarities = matrix @ matrix.T
    # Greedy complete-link clustering. Each candidate must resemble every member.
    clusters: list[list[int]] = []
    for index in range(len(vectors)):
        best_cluster = None
        best_score = embedder.threshold
        for cluster in clusters:
            similarity = float(similarities[index, cluster].min())
            if similarity >= best_score:
                best_cluster, best_score = cluster, similarity
        if best_cluster is None:
            clusters.append([index])
        else:
            best_cluster.append(index)
    for cluster in clusters:
        current = [i for i in cluster if selected[i].created_at >= cutoff]
        if not current:
            continue
        baseline_count = len(cluster) - len(current)
        evidence = [selected[i] for i in current]
        representative = max(current, key=lambda i: float(similarities[i, cluster].sum()))
        title = selected[representative].text
        max_severity = max(ticket.severity for ticket in evidence)
        spike = len(current) >= 3 and len(current) >= 2 * max(1, baseline_count)
        first = evidence[0].created_at
        nearby = [release for release in releases if first - timedelta(days=3) <= release.date <= first]
        release = max(nearby, key=lambda item: (item.date, item.version), default=None)
        report.issues.append(Issue(
            title=title, current_count=len(current), baseline_count=baseline_count, max_severity=max_severity,
            priority_score=len(current) * max_severity * (2 if spike else 1), spike=spike,
            related_release=release, evidence=evidence,
            engineering_task=f"Investigate '{title}'. Review {len(current)} current tickets (previous window: {baseline_count}), reproduce the behavior, and document the fix or mitigation.",
        ))
    report.issues.sort(key=lambda issue: (-issue.priority_score, issue.title))
    return report
