"""Collect process-local Prometheus metrics for HTTP requests."""

from time import perf_counter

from prometheus_client import CollectorRegistry, Counter, Histogram
from starlette.types import ASGIApp, Message, Receive, Scope, Send


LABELS = ("method", "route", "status_code")
METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT"}
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1, 2.5, 5, 10)


class HttpMetrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "sentiment_http_requests_total", "Completed HTTP requests.", LABELS,
            registry=self.registry,
        )
        self.errors = Counter(
            "sentiment_http_errors_total", "HTTP requests completed with a 4xx or 5xx status.",
            LABELS, registry=self.registry,
        )
        self.duration = Histogram(
            "sentiment_http_request_duration_seconds", "Time spent handling HTTP requests.",
            LABELS, buckets=BUCKETS, registry=self.registry,
        )

    def observe(self, method: str, route: str, status_code: int, seconds: float) -> None:
        labels = (method, route, str(status_code))
        self.requests.labels(*labels).inc()
        if 400 <= status_code < 600:
            self.errors.labels(*labels).inc()
        self.duration.labels(*labels).observe(seconds)


class HttpMetricsMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == "/metrics":
            await self.app(scope, receive, send)
            return

        started = perf_counter()
        status_code = 500

        async def capture_status(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, capture_status)
        finally:
            route = getattr(scope.get("route"), "path", "unmatched")
            method = scope["method"]
            scope["app"].state.http_metrics.observe(
                method if method in METHODS else "OTHER",
                route, status_code, perf_counter() - started,
            )
