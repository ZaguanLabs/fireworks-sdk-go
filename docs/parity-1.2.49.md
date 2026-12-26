# Fireworks Go SDK 1.2.49

This release tracks [fireworks-ai 1.2.49](https://pypi.org/project/fireworks-ai/1.2.49/) and includes the changes since 1.2.44.

- **Sampling.** Save a pinned snapshot or publish ephemeral serverless weights with `SaveWeightsAndGetSamplingClient`. Inflight samplers carry a minimum weight version and a unique prompt-cache namespace. The client handles publication conflicts (409) and replicas that are still loading weights (425).
- **Training.** Protobuf v2 supports shared rollout-token references, scalar advantages, scalar tensors, sparse CSR inputs and custom-loss graphs. Queue reporting includes estimated wait time. Future polling honors bounded `Retry-After` delays. Retriable free-tier throttling produces one notice per client.
- **Custom losses.** Register an explicit graph with `CreateCustomLoss` and reuse its session-bound handle. Go callers supply a gradient callback for local execution. PyTorch tracing and automatic differentiation are outside the Go API. See the [examples](training-sdk.md#sampling-and-custom-losses).
- **Deployment migration.** The generated reinforcement fine-tuning step and create parameters no longer expose `HotLoadDeploymentID`. Create the trainer first, then set `DeploymentConfig.HotLoadTrainerJob` on the deployment. Hot loading requires an explicit trainer or bucket.
- **Authentication.** Short workload identity selectors resolve against the configured account, a qualified sibling selector, the client's default account or `FIREWORKS_ACCOUNT_ID`. Changing a client's default account requalifies its short selectors.

## Verification

The [source archive](https://pypi.org/project/fireworks-ai/1.2.49/#files) matched SHA-256 `5b83d35fd4c33a864842f889555ddbc5d92e505a7899fe5617662f6b6f514d92`. All 469 Python modules in the rebuilt wheel matched the published wheel byte for byte. The [REST catalog](resource-type-parity-1.2.49.md) accounts for 98 methods in 21 resources and all 359 expected public type names.

Local checks include `go test -race -count=1 ./...`, `go vet ./...`, `go build ./...` and an isolated TITO runtime build. Tests use Python-generated protobuf fixtures and local HTTP servers. Live inference, paid training, deployment provisioning and RDMA hardware were outside these checks.
