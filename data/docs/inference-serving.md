# Inference Serving

Helios hosts model inference endpoints behind a shared gateway.

## Autoscaling

Inference replicas scale on GPU utilization and queue depth. A deployment scales out when average GPU utilization stays above 70 percent for 3 minutes or when the request queue exceeds 50 requests per replica. It scales in after 15 minutes below 30 percent utilization. The minimum is 2 replicas per endpoint so that a single replica failure does not cause an outage.

## Latency targets

The gateway targets a p95 time to first token under 800 milliseconds for interactive endpoints. Batch endpoints have no latency target but must finish jobs within 24 hours.

## Rate limiting

Each API key is limited to 600 requests per minute by default. Requests over the limit receive HTTP 429 with a `retry-after` header. Clients should back off exponentially and honor `retry-after`.

## Model rollout

New model versions are rolled out with shadow traffic first: the new version receives a copy of 5 percent of production requests and its responses are compared offline before any user sees them.
