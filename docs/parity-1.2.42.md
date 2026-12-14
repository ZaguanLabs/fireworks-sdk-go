# Fireworks Python SDK 1.2.42 comparison

The PyPI source archive matched SHA-256 `c27de6345b3746804e1524daf9a695b5119d9bd3fa24798fd7a1a37bd2f1ccf5`. The source and rebuilt archive are unpacked under `docs/fireworks-py/fireworks_ai-1.2.42/`.

- The [REST catalog](resource-type-parity-1.2.42.md) checks all expected resource methods and public type names.
- The REST client can exchange an OIDC subject token for a short-lived Fireworks API key and reuse or refresh that key across requests.
- Training supports AdamW and DiMuon optimizer selection, optimizer-aware model creation, typed DiMuon steps, and checkpoint optimizer metadata for serverless full-state resume.
- Deployment sampling reads SSE incrementally and records first-token timing. Raw log probabilities are used as a fallback only for neutral sampling options.
- TITO can join an exact checkpoint after token drift, continue length-truncated turns, limit policy sampling calls, reuse verified prompt prefixes, and listen on a private Unix socket.

The local Go tests exercise these contracts with loopback services. Live workload identity and DiMuon training were outside those tests. This comparison was an intermediate checkpoint. The [1.2.44 release](parity-1.2.44.md) includes the isolated Go sidecar runtime export.
