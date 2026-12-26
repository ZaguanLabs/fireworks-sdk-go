package sdk

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	pb "github.com/ZaguanLabs/fireworks-sdk-go/training/sdk/internal/wire"
	training "github.com/ZaguanLabs/fireworks-sdk-go/training/types"
	"google.golang.org/protobuf/proto"
)

func Test1249RateLimitAndPollBackoff(t *testing.T) {
	var logs bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logs, nil)))
	defer slog.SetDefault(old)
	s := NewDeploymentSampler("https://example.com", "model", "key")
	clone := s.CopyForR3Binding("", "")
	h := http.Header{"Fireworks-Rejection-Reason": {FreeTierRateLimited}, "Retry-After": {"90"}}
	s.freeTierNotice.observe(400, h, nil)
	s.freeTierNotice.observe(429, nil, nil)
	if logs.Len() != 0 {
		t.Fatal(logs.String())
	}
	clone.freeTierNotice.observe(429, h, nil)
	s.freeTierNotice.observe(429, h, nil)
	var other rateLimitNotice
	other.observe(429, nil, []byte(`{"error":{"details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"FREE_TIER_RATE_LIMITED"}]}}`))
	if strings.Count(logs.String(), FreeTierRateLimitNotice) != 2 {
		t.Fatal(logs.String())
	}
	_, err := decodeTrainingResponse(&http.Response{StatusCode: 503, Header: h}, nil)
	if got := futureBackoff(0, err.(*NativeTrainingError).RetryAfter); got != time.Minute {
		t.Fatal(got)
	}
	if got := futureBackoff(0, nil); got < 375*time.Millisecond || got > 500*time.Millisecond {
		t.Fatal(got)
	}
}

func Test1249LossValueTypes(t *testing.T) {
	inputs, graph := graph1249()
	graph.Nodes[1].Args = append(graph.Nodes[1].Args, 1.0, 1)
	req, _, err := encodeCustomLoss("session", training.CreateCustomLossRequest{Name: "test", Inputs: inputs, Graph: graph})
	if err != nil || req.Graph.Nodes[1].Args[1].GetFloatValue() != 1 || req.Graph.Nodes[1].Args[2].GetIntValue() != 1 {
		t.Fatal(req, err)
	}
	raw, err := json.Marshal([]any{TensorData{}, TensorData{Shape: []int{}}, training.TensorData{}, training.TensorData{Shape: []int{}}})
	if err != nil || bytes.Count(raw, []byte(`"shape":[]`)) != 2 || bytes.Count(raw, []byte(`"shape"`)) != 2 {
		t.Fatal(string(raw), err)
	}
}

func rollout1249() *RoutingReferences {
	return &RoutingReferences{Length: 3, Files: []RoutingFile{{"store_id": "store", "file_id": "12345678-9abc-4def-8123-456789abcdef", "format": "parquet_v1", "row_count": 3, "expires_at": 1900000000}}, Spans: []RoutingSpan{{Count: 3, FileIndex: intPointer(0), FileRowStart: intPointer(0)}}}
}

func Test1249RolloutWire(t *testing.T) {
	refs := rollout1249()
	input, err := ModelInputFromRolloutTokens(refs)
	if err != nil {
		t.Fatal(err)
	}
	if n, ok := modelInputPositionCount(input); !ok || n != 2 {
		t.Fatal("expected L-1 positions", n)
	}
	zero := 0.0
	datum := TrainingDatum{ModelInput: input, Advantage: &zero, LossFnInputs: map[string]TensorData{"scale": {Data: []float32{1.25}, Shape: []int{}, DType: "float32"}}}
	encoded, err := encodeDatum(datum)
	if err != nil {
		t.Fatal(err)
	}
	// Generated with training_v2_pb2 from the upstream 1.2.49 source distribution.
	raw, err := proto.Marshal(encoded)
	if err != nil || hex.EncodeToString(raw) != "12130a057363616c65120a08021a040000a03f20013a4b080312410a0573746f7265122431323334353637382d396162632d346465662d383132332d3435363738396162636465661a0a706172717565745f763120032880e6fe89071a04080020034500000000" {
		t.Fatalf("datum %x %v", raw, err)
	}
	scalar, err := decodeTensor(encoded.LossFnInputs["scale"])
	if err != nil || scalar.Shape == nil || len(scalar.Shape) != 0 {
		t.Fatal(scalar, err)
	}
	trainer := &FiretitanTrainingClient{Communication: CommsV2, SupportsRolloutTokensReferences: true, R3StoreID: "store"}
	if err = trainer.ValidateRoutingData([]TrainingDatum{datum}); err != nil {
		t.Fatal(err)
	}
	other := rollout1249()
	other.Files[0]["expires_at"] = 1900000100
	otherInput, err := ModelInputFromRolloutTokens(other)
	if err != nil {
		t.Fatal(err)
	}
	if err = trainer.ValidateRoutingData([]TrainingDatum{datum, {ModelInput: otherInput}}); err == nil {
		t.Fatal("conflicting files accepted")
	}
	if _, err = ValidateRolloutTokensReferences(refs, "store", time.Unix(1899999999, 0), time.Second); err == nil {
		t.Fatal("expired reference accepted")
	}
	trainer.Communication = CommsV1
	if err = trainer.ValidateRoutingData([]TrainingDatum{datum}); err == nil {
		t.Fatal("v1 accepted rollout")
	}
	datum.LossFnInputs["advantages"] = TensorData{}
	if _, err = encodeDatum(datum); err == nil {
		t.Fatal("conflicting advantages accepted")
	}
}

func Test1249ScalarCSRAndQueue(t *testing.T) {
	sparse := TensorData{Data: []int64{1, 2, 4}, DType: "int64", Shape: []int{2, 2}, SparseCrowIndices: []int{0, 2, 3}, SparseColIndices: []int{1, 1, 0}}
	wire, err := encodeTensor(sparse)
	if err != nil {
		t.Fatal(err)
	}
	dense, err := decodeTensor(wire)
	if err != nil || !reflect.DeepEqual(dense.Data, []int64{0, 3, 4, 0}) {
		t.Fatal(dense, err)
	}
	sparse.SparseCrowIndices = []int{0, 4, 3}
	if _, err = encodeTensor(sparse); err == nil {
		t.Fatal("bad CSR accepted")
	}
	raw, _ := hex.DecodeString("0a0b2209190000000000001e40")
	var msg pb.FutureResponse
	if err = proto.Unmarshal(raw, &msg); err != nil {
		t.Fatal(err)
	}
	out, err := decodeFuture(&msg, http.Header{}, "forward")
	if err != nil || out["queue_snapshot"].(map[string]any)["estimated_wait_seconds"] != 7.5 {
		t.Fatal(out, err)
	}
}

func Test1249Capture(t *testing.T) {
	s := NewDeploymentSampler("https://example.test", "m", "k")
	defer s.Close()
	s.NegotiateRoutingMatrixFormat(RoutingParquetV1, "store")
	opts := CompletionRequestOptions{IncludeRolloutTokens: true}
	if _, err := s.routingRequest(context.Background(), map[string]any{}, opts); err == nil {
		t.Fatal("capture without logprobs")
	}
	h, err := s.routingRequest(context.Background(), map[string]any{"logprobs": true}, opts)
	if err != nil || h.Get(RolloutTokensFormatHeader) != "parquet_v1" || h.Get(R3StoreHeader) != "store" {
		t.Fatal(h, err)
	}
	choice := map[string]any{"token_ids": []int{3, 4}, "prompt_token_ids": []int{9}, "r3_store_id": "store", "rollout_tokens_format": "parquet_v1", "rollout_tokens_references": rollout1249()}
	result := map[string]any{"choices": []any{choice}}
	parse := func() ([]SampledCompletion, error) {
		return s.parseCompletionsResult(result, []int{9}, 0, false, false, false, nil, false, false, false, true)
	}
	rows, err := parse()
	if err != nil || len(rows) != 1 || rows[0].RolloutTokensReferences == nil {
		t.Fatal(rows, err)
	}
	delete(choice, "rollout_tokens_format")
	if _, err = parse(); err == nil {
		t.Fatal("partial reference accepted")
	}
	delete(choice, "rollout_tokens_references")
	rows, err = parse()
	if err != nil || rows[0].RolloutTokensUnavailableReason != "not_returned_by_deployment" {
		t.Fatal(rows, err)
	}
}

func Test1249Inflight(t *testing.T) {
	var posts, requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		switch r.URL.Path {
		case "/training/v1/serverless/api/v1/publish_inflight_weights":
			n := posts.Add(1)
			if n > 3 {
				t.Error("unexpected publish")
				w.WriteHeader(400)
				return
			}
			if body["session_id"] != "ts-a" || body["weight_version"] != []float64{1, 8, 9}[n-1] || !strings.HasPrefix(stringFromAny(body["model_path"]), "inflight-") {
				t.Error(body)
			}
			if n == 1 {
				w.WriteHeader(409)
				io.WriteString(w, `{"current_weight_version":7}`)
				return
			}
			io.WriteString(w, "{}")
		case "/training/v1/serverless/inference/v1/completions":
			if r.Header.Get("Fireworks-Min-Weight-Version") != "8" || r.Header.Get("Fireworks-Inflight-Sampling") != "1" || !strings.HasSuffix(stringFromAny(body["prompt_cache_isolation_key"]), ":caller") {
				t.Error(body)
			}
			if requests.Add(1) == 1 {
				w.WriteHeader(425)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"id\":\"r\",\"choices\":[{\"index\":0,\"text\":\"x\",\"token_ids\":[4],\"prompt_token_ids\":[2],\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
		default:
			t.Error(r.URL)
			w.WriteHeader(400)
		}
	}))
	defer server.Close()
	service, err := NewFiretitanServiceClient(FiretitanServiceClientOptions{BaseURL: server.URL + "/training/v1/serverless", APIKey: "test", TrainingSessionID: "ts-a"})
	if err != nil {
		t.Fatal(err)
	}
	saver := &fakeSamplerSaver{}
	client := &FiretitanTrainingClient{Service: service, RunName: "accounts/acct/trainingRuns/run-test", ModelID: "run-test:train:1", WeightSyncer: NewWeightSyncer(WeightSyncerConfig{PolicyClient: saver})}
	ctx := context.Background()
	if _, err = client.SaveWeightsAndGetSamplingClient(ctx, "bad", nil, "inflight"); err == nil || len(saver.calls) != 0 {
		t.Fatal("named inflight save accepted")
	}
	first, err := client.SaveWeightsAndGetSamplingClient(ctx, "", nil, "inflight")
	if err != nil {
		t.Fatal(err)
	}
	second, err := client.SaveWeightsAndGetSamplingClient(ctx, "", nil, "inflight")
	if err != nil {
		t.Fatal(err)
	}
	if first.DeploymentSampler.CacheNamespace == second.DeploymentSampler.CacheNamespace || client.WeightSyncer.BaseSaved || len(saver.calls) != 2 || posts.Load() != 3 {
		t.Fatal("inflight publication state")
	}
	encoded, err := first.GetSamplerHandle()
	if err != nil {
		t.Fatal(err)
	}
	copy, err := FiretitanSamplingClientFromHandle(encoded, "test", nil)
	if err != nil {
		t.Fatal(err)
	}
	s := copy.DeploymentSampler
	if !s.Inflight || s.MinWeightVersion == nil || *s.MinWeightVersion != 8 || s.CacheNamespace != first.DeploymentSampler.CacheNamespace || !strings.Contains(s.Model, "/trainingSessions/ts-a/checkpoints/acct/run-test/inflight-") {
		t.Fatal(s.Model)
	}
	s.Sleep = func(time.Duration) {}
	_, _, err = s.StreamCompletions(ctx, []int{2}, CompletionRequestOptions{MaxTokens: 1, Extra: map[string]any{"prompt_cache_isolation_key": "caller"}})
	if err != nil || requests.Load() != 2 {
		t.Fatal(err, requests.Load())
	}
	service.ServerlessSessionID = ""
	client.ComputeBackend = NewNativeTrainingRuntime(nil, "ts-created")
	snapshot, err := client.SaveWeightsAndGetSamplingClient(ctx, "step-1", nil)
	if err != nil || snapshot.DeploymentSampler.Inflight || !client.WeightSyncer.BaseSaved || !strings.HasPrefix(snapshot.DeploymentSampler.Model, "accounts/acct/trainingSessions/ts-created/checkpoints/") {
		t.Fatal(snapshot, err)
	}
}

func graph1249() ([]CustomLossInput, CustomLossGraph) {
	return []CustomLossInput{{Name: "logprobs", Rank: 1}}, CustomLossGraph{Nodes: []CustomLossNode{
		{Op: "placeholder", Name: "logprobs", Target: "logprobs"},
		{Op: "call_method", Name: "total", Target: "sum", Args: []any{LossRef("logprobs")}},
		LossOutput("total", map[string]string{"custom/total:sum": "total"}),
	}}
}

func Test1249CustomLoss(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		switch r.URL.Path {
		case "/api/v2/create_custom_loss":
			calls.Add(1)
			var req pb.CreateCustomLossRequest
			if proto.Unmarshal(data, &req) != nil || r.Header.Get(sessionHeader) != "session" || req.Graph.GetFormat() != 1 || len(req.Graph.Nodes) != 3 || req.Graph.Nodes[1].Args[0].GetMapValue().Values["ref"].GetStringValue() != "logprobs" {
				t.Error(&req)
			}
			replyV2(t, w, &pb.CreateCustomLossResponse{LossId: "loss-1"})
		case "/api/v2/forward_backward":
			var req pb.TrainingRequest
			if proto.Unmarshal(data, &req) != nil || req.LossFn != "custom" || req.LossFnConfig["loss_id"].GetStringValue() != "loss-1" {
				t.Error(&req)
			}
			w.Header().Set(requestHeader, "job")
			replyV2(t, w, &pb.SubmitResponse{})
		case "/api/v2/retrieve_future":
			replyV2(t, w, &pb.FutureResponse{Outcome: &pb.FutureResponse_Training{Training: &pb.TrainingResult{Metrics: map[string]float64{"custom/total:sum": 2}}}})
		default:
			t.Error(r.URL)
			w.WriteHeader(400)
		}
	}))
	defer server.Close()
	r := NewNativeTrainingRuntime(NewTrainingRestClient("test", server.URL), "session")
	r.sessionWire.version.Store(2)
	c := &FiretitanTrainingClient{ComputeBackend: r, ModelID: "model", SupportsCustomLossGraph: true}
	inputs, graph := graph1249()
	ctx := context.Background()
	h, err := c.CreateCustomLoss(ctx, "sum", inputs, graph)
	if err != nil || h.LossID != "loss-1" {
		t.Fatal(h, err)
	}
	if _, err = c.CreateCustomLoss(ctx, "sum", inputs, graph); err != nil || calls.Load() != 1 {
		t.Fatal("loss registration was not cached", err)
	}
	data := []TrainingDatum{{ModelInput: ModelInputFromInts([]int{1}), LossFnInputs: map[string]TensorData{"target_tokens": {DType: "int64", Data: []int{2}}}}}
	out, err := c.ForwardBackwardCustomLoss(ctx, data, h)
	if err != nil || out.Metrics["custom/total:sum"] != 2 {
		t.Fatal(out, err)
	}
	graph.Nodes[1].Target = "invalid"
	if _, err = c.CreateCustomLoss(ctx, "bad", inputs, graph); err == nil {
		t.Fatal("bad graph accepted")
	}
}

type fallback1249 struct{ parity1219Backend }

func (b *fallback1249) Forward(_ context.Context, opts ForwardBackwardOptions) (ForwardBackwardOutput, error) {
	return ForwardBackwardOutput{LossFnOutputs: []map[string]any{{"logprobs": TensorData{Data: []float32{1, 2}, DType: "float32"}}}}, nil
}
func Test1249LocalLoss(t *testing.T) {
	b := &fallback1249{}
	c := &FiretitanTrainingClient{ComputeBackend: b, ModelID: "model"}
	inputs, graph := graph1249()
	ctx := context.Background()
	h, err := c.CreateCustomLoss(ctx, "sum", inputs, graph, func(_ []TrainingDatum, _ []TensorData) ([]TensorData, map[string]float64, error) {
		return []TensorData{{Data: []float32{1, 1}}}, map[string]float64{"custom/total:sum": 3}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	out, err := c.ForwardBackwardCustomLoss(ctx, []TrainingDatum{{LossFnInputs: map[string]TensorData{"target_tokens": {DType: "int64", Data: []int{2, -1}}}}}, h)
	if err != nil || out.Metrics["custom/total:sum"] != 3 || !reflect.DeepEqual(b.backwardOptions.Data[0].LossFnInputs["weights"].Data, []float32{-1, 0}) {
		t.Fatal(out, err)
	}
}

func Test1249TrainerBinding(t *testing.T) {
	hosted := " fw_hosted "
	external := " s3 "
	job := " accounts/acct/rlorTrainerJobs/one "
	for _, cfg := range []DeploymentConfig{{EnableHotLoad: proto.Bool(true)}, {HotLoadBucketType: &hosted}, {HotLoadTrainerJob: job, EnableHotLoad: proto.Bool(false)}, {HotLoadBucketType: &external, HotLoadTrainerJob: job}} {
		if cfg.Validate() == nil {
			t.Fatal("invalid binding accepted")
		}
	}
	cfg := DeploymentConfig{HotLoadTrainerJob: job, HotLoadBucketType: &hosted}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	b := BuildDeploymentBody(cfg)
	if b["hotLoadTrainerJob"] != strings.TrimSpace(job) || b["hotLoadBucketType"] != "FW_HOSTED" || b["enableHotLoad"] != true {
		t.Fatal(b)
	}
	if !IsCodeFreeModelName("glm53_flash_high") || !IsCodeFreeModelName("deepseek-ai/DeepSeek-V4.1-Flash-1214") || IsCodeFreeModelName("path/glm53_flash_high") {
		t.Fatal("tokenizer model identity")
	}
}
