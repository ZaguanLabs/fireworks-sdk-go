package sdk

import (
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	fireworks "github.com/ZaguanLabs/fireworks-sdk-go"
	pb "github.com/ZaguanLabs/fireworks-sdk-go/training/sdk/internal/wire"
	"google.golang.org/protobuf/proto"
)

func replyV2(t *testing.T, w http.ResponseWriter, msg proto.Message) {
	t.Helper()
	wire, err := proto.Marshal(msg)
	if err != nil {
		t.Error(err)
		return
	}
	w.Header().Set("Content-Type", protobufType)
	w.Write(wire)
}

func TestTrainingProtobufPythonFixtures(t *testing.T) {
	// Generated with the official training_v2_pb2 module from fireworks-ai 1.2.44.
	const pythonRequest = "0801122a0a0c0a0a0a0805000000fdffffff121a0a0777656967687473120f08021201021a080000003f000080bf1a0d63726f73735f656e74726f707922160a0873657474696e6773120a32080a0208010a022800"
	const pythonResult = "223a0a086c6f6770726f6273121d0a1b0a086c6f6770726f6273120f08021201021a08000080ffcdcc4cbf1a0f0a046c6f7373110000000000000440"
	var polls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !isProtobuf(r.Header) || r.Header.Get(acceptTraining) != "v2" || r.Header.Get("Accept") != protobufType {
			t.Error("missing v2 headers")
		}
		data, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
			return
		}
		switch r.URL.Path {
		case "/api/v2/create_session":
			var m pb.CreateSessionRequest
			if proto.Unmarshal(data, &m) != nil || m.SdkVersion != fireworks.Version {
				t.Error("invalid SDK version")
			}
			replyV2(t, w, &pb.CreateSessionResponse{SessionId: "s"})
		case "/api/v2/create_model":
			var m pb.CreateModelRequest
			if proto.Unmarshal(data, &m) != nil || m.BaseModel != "base" || m.Optimizer != "dimuon" || m.GetLoraConfig().GetRank() != 8 || r.Header.Get(sessionHeader) != "s" {
				t.Errorf("create_model: %v", &m)
			}
			w.Header().Set(requestHeader, "model-job")
			replyV2(t, w, &pb.SubmitResponse{RequestId: "ignored"})
		case "/api/v2/forward_backward":
			if r.Header.Get(modelHeader) != "model" || hex.EncodeToString(data) != pythonRequest {
				t.Errorf("unexpected training request: %x", data)
			}
			w.Header().Set(requestHeader, "train-job")
			replyV2(t, w, &pb.SubmitResponse{})
		case "/api/v2/retrieve_future":
			switch r.Header.Get(requestHeader) {
			case "model-job":
				w.Header().Set(modelHeader, "model")
				w.Header().Set("X-Fireworks-Future-Op", "create_model")
				replyV2(t, w, &pb.FutureResponse{Outcome: &pb.FutureResponse_CreateModel{CreateModel: &pb.CreateModelResult{ModelId: "ignored", R3StoreId: "store", LossCapabilities: &pb.LossCapabilities{SupportsMcScoreCentering: proto.Bool(true)}}}})
			case "train-job":
				var poll pb.RetrieveFutureRequest
				n := polls.Add(1)
				if proto.Unmarshal(data, &poll) != nil || poll.AllowMetadataOnly != (n < 3) {
					t.Errorf("poll %d metadata=%v", n, poll.AllowMetadataOnly)
				}
				switch n {
				case 1:
					replyV2(t, w, &pb.FutureResponse{Outcome: &pb.FutureResponse_Pending{Pending: &pb.FuturePending{Message: "running"}}})
				case 2:
					replyV2(t, w, &pb.FutureResponse{Outcome: &pb.FutureResponse_Metadata{Metadata: &pb.FutureMetadata{ResponsePayloadSize: 60}}})
				default:
					w.Header().Set("Content-Type", protobufType)
					w.Header().Set("X-Fireworks-Future-State", "done")
					w.Header().Set("X-Fireworks-Future-Op", "forward_backward")
					b, _ := hex.DecodeString(pythonResult)
					w.Write(b)
				}
			default:
				t.Error("missing request id")
			}
		default:
			t.Errorf("unexpected route %s", r.URL)
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	runtime := NewNativeTrainingRuntime(NewTrainingRestClient("test", server.URL), "")
	runtime.PollInterval = time.Millisecond
	created, err := runtime.CreateModel(ctx, FiretitanProvisioningConfig{BaseModel: "base", LoraRank: 8, Optimizer: OptimizerDiMuon}, nil)
	if err != nil || created.ModelID != "model" || created.RoutingMatrixFormat != RoutingParquetV1 || created.SupportsMCScoreCentering == nil || !*created.SupportsMCScoreCentering {
		t.Fatalf("model: %+v %v", created, err)
	}
	opts := ForwardBackwardOptions{ModelID: "model", LossFn: LossFnCrossEntropy, LossFnConfig: map[string]any{"settings": []any{true, math.NaN()}}, Data: []TrainingDatum{{ModelInput: ModelInputFromInts([]int{5, -3}), LossFnInputs: map[string]TensorData{"weights": {Data: []float32{0.5, -1}, Shape: []int{2}, DType: "float32"}}}}}
	// An invalid datum must not consume the next model sequence.
	opts.Data[0].ModelInput["top_sampling_references"] = map[string]any{}
	var unsupported *V2UnsupportedError
	if _, err := runtime.ForwardBackward(ctx, opts); !errors.As(err, &unsupported) {
		t.Fatal(err)
	}
	delete(opts.Data[0].ModelInput, "top_sampling_references")
	result, err := runtime.ForwardBackward(ctx, opts)
	if err != nil || result.Metrics["loss"] != 2.5 || len(result.LossFnOutputs) != 1 {
		t.Fatalf("training: %+v %v", result, err)
	}
	values := result.LossFnOutputs[0]["logprobs"].(map[string]any)["data"].([]float32)
	if !math.IsInf(float64(values[0]), -1) || values[1] != -0.8 {
		t.Fatal(values)
	}
}

func TestTrainingProtocolTransitions(t *testing.T) {
	for _, tc := range []struct {
		name    string
		codes   []int
		paths   []string
		wantErr bool
	}{
		{"upgrade", []int{404, 426, 200}, []string{"v2", "v1", "v2"}, false},
		{"bounded", []int{405, 426, 404}, []string{"v2", "v1", "v2"}, true},
		{"fallback", []int{415, 200}, []string{"v2", "v1"}, false},
		{"protobuf_error", []int{404}, []string{"v2"}, true},
		{"auth", []int{403}, []string{"v2"}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				i := int(calls.Add(1)) - 1
				if i >= len(tc.paths) || r.URL.Path != "/api/"+tc.paths[i]+"/create_session" || r.Header.Get(acceptTraining) != "v2" {
					t.Errorf("call %d %s", i, r.URL)
					w.WriteHeader(400)
					return
				}
				if tc.name == "protobuf_error" {
					w.Header().Set("Content-Type", protobufType)
					w.WriteHeader(404)
					replyV2(t, w, &pb.Error{Message: "missing model", Category: "User"})
					return
				}
				if tc.codes[i] != 200 {
					w.WriteHeader(tc.codes[i])
					return
				}
				if tc.paths[i] == "v1" {
					fmt.Fprint(w, `{"session_id":"ok"}`)
					return
				}
				replyV2(t, w, &pb.CreateSessionResponse{SessionId: "ok"})
			}))
			defer server.Close()
			runtime := NewNativeTrainingRuntime(NewTrainingRestClient("test", server.URL), "")
			result, err := runtime.Request(context.Background(), http.MethodPost, "create_session", map[string]any{})
			if (err != nil) != tc.wantErr || calls.Load() != int32(len(tc.paths)) || !tc.wantErr && result["session_id"] != "ok" {
				t.Fatalf("result %v err %v calls %d", result, err, calls.Load())
			}
		})
	}
}

func TestTrainingServerlessTierAndRouting(t *testing.T) {
	t.Setenv(TrainingTierEnv, "free")
	var count atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/create_model") && r.Header.Get(TrainingTierHeader) != "" {
			t.Error("tier leaked beyond create_model")
		}
		switch strings.TrimPrefix(r.URL.Path, "/training/v1/serverless/api/") {
		case "v2/create_model":
			if count.Add(1) == 1 {
				if r.Header.Get(TrainingTierHeader) != "free" {
					t.Error("missing default tier")
				}
				http.NotFound(w, r)
				return
			}
			if r.Header.Get(TrainingTierHeader) != "paid" {
				t.Error("missing tier override")
			}
			w.Header().Set(requestHeader, "job")
			replyV2(t, w, &pb.SubmitResponse{})
		case "v1/create_model":
			if r.Header.Get(TrainingTierHeader) != "free" {
				t.Error("fallback dropped tier")
			}
			fmt.Fprint(w, `{"model_id":"old"}`)
		case "v2/retrieve_future":
			w.Header().Set(modelHeader, "new")
			replyV2(t, w, &pb.FutureResponse{Outcome: &pb.FutureResponse_CreateModel{CreateModel: &pb.CreateModelResult{}}})
		case "v1/get_info":
			fmt.Fprint(w, `{"model_id":"old"}`)
		case "v2/get_info":
			if r.Header.Get(modelHeader) != "new" {
				t.Error("bad model routing")
			}
			replyV2(t, w, &pb.GetInfoResponse{ModelId: "new", TokenizerId: "tok:rev"})
		default:
			t.Errorf("unexpected path %s", r.URL.Path)
			w.WriteHeader(400)
		}
	}))
	defer server.Close()
	endpoint := server.URL + "/training/v1/serverless"
	opts := FiretitanServiceClientOptions{APIKey: "test", BaseURL: endpoint, Config: FiretitanProvisioningConfig{BaseModel: "base"}}
	svc, err := NewFiretitanServiceClient(opts)
	if err != nil {
		t.Fatal(err)
	}
	runtime := NewNativeTrainingRuntime(NewTrainingRestClient("test", endpoint), "session")
	ctx := context.Background()
	for _, tier := range []TrainingTier{"", TrainingTierPaid} {
		if _, err := svc.CreateTrainingClient(ctx, CreateFiretitanTrainingClientOptions{TrainingTier: tier, ComputeBackend: runtime, RunName: "test"}); err != nil {
			t.Fatal(err)
		}
	}
	for _, model := range []string{"old", "new"} {
		info, err := runtime.GetInfo(ctx, model)
		if err != nil || info["model_id"] != model {
			t.Fatalf("%s: %v %v", model, info, err)
		}
	}
	opts.AdditionalHeaders = map[string]string{"fireworks-training-tier": "free"}
	if _, err := NewFiretitanServiceClient(opts); err == nil {
		t.Fatal("accepted raw tier")
	}
	opts.AdditionalHeaders = nil
	t.Setenv(TrainingTierEnv, "unknown")
	if _, err := NewFiretitanServiceClient(opts); err == nil {
		t.Fatal("accepted invalid tier")
	}
}

func TestTrainingTierRefusal(t *testing.T) {
	for _, reason := range []string{"FREE_TIER_LIMIT", "TRAINING_TIER_INVALID", "PAYMENT_METHOD_REQUIRED", "FREE_TIER_RATE_LIMITED"} {
		var attempts atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if attempts.Add(1) > 1 {
				fmt.Fprint(w, "{}")
				return
			}
			w.WriteHeader(429)
			fmt.Fprintf(w, `{"error":{"message":"refused","details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":%q}]}}`, reason)
		}))
		rest := NewTrainingRestClient("test", srv.URL, WithTrainingRetryOptions(RequestRetryOptions{Sleep: func(time.Duration) {}}))
		resp, err := rest.Post(context.Background(), "/api/v1/create_model", nil, nil)
		if resp != nil {
			resp.Body.Close()
		}
		srv.Close()
		var tier *FreeTierError
		if reason == "FREE_TIER_RATE_LIMITED" {
			if err != nil || attempts.Load() != 2 {
				t.Fatal(reason, err, attempts.Load())
			}
		} else if !errors.As(err, &tier) || tier.Reason != reason || attempts.Load() != 1 {
			t.Fatal(reason, err, attempts.Load())
		}
	}
}

func TestTrainingProgressAndMalformedResults(t *testing.T) {
	var logs bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logs, nil)))
	defer slog.SetDefault(old)
	var p trainingProgress
	for _, stage := range []string{"Preparing", "Loading"} {
		for _, pct := range []string{"", " 42%", " 44%", " 97%"} {
			p.log("load_weights", "req", map[string]any{"path": "cross_job://job/step-2"}, map[string]any{"progress": stage + ":" + pct})
		}
	}
	if strings.Count(logs.String(), "LoadWeights step-2 is in progress") != 6 || strings.Contains(logs.String(), "44%") {
		t.Fatal(logs.String())
	}
	if _, err := decodeFuture(&pb.FutureResponse{}, nil, "save_weights"); err == nil {
		t.Fatal("empty outcome")
	}
	m := &pb.FutureResponse{Outcome: &pb.FutureResponse_SaveWeights{SaveWeights: &pb.SaveWeightsResult{Path: "s"}}}
	if _, err := decodeFuture(m, http.Header{"X-Fireworks-Future-State": {"pending"}}, "save_weights"); err == nil {
		t.Fatal("conflicting state")
	}
	if _, err := decodeFuture(m, nil, "load_weights"); err == nil {
		t.Fatal("conflicting result")
	}
	if _, err := decodeTensor(&pb.Tensor{Dtype: pb.DType_DTYPE_FLOAT32, Data: []byte{1}}); err == nil {
		t.Fatal("truncated tensor")
	}
	if _, err := decodeTensor(&pb.Tensor{Dtype: pb.DType_DTYPE_INT64, Shape: []int64{2}, Data: make([]byte, 8)}); err == nil {
		t.Fatal("invalid tensor shape")
	}
}

func TestRenewedKeyAndTrainingIdentity(t *testing.T) {
	path := filepath.Join(t.TempDir(), "key")
	write := func(key string) {
		if err := os.WriteFile(path, []byte(key), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("first")
	t.Setenv("FIREWORKS_API_KEY_FILE", path)
	t.Setenv("FIREWORKS_API_KEY", "first")
	mounted := NewTrainingRestClient("first", "")
	static := NewTrainingRestClient("other", "")
	write("second\n")
	if mounted.Headers(nil).Get("X-Api-Key") != "second" || static.APIKey() != "other" {
		t.Fatal("key rotation")
	}
	write("")
	if mounted.APIKey() != "second" {
		t.Fatal("empty replacement")
	}
	var exchanges atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/oauth/token" {
			fmt.Fprintf(w, `{"access_token":"key-%d","expires_in":3600}`, exchanges.Add(1))
			return
		}
		payload, _ := io.ReadAll(r.Body)
		key := r.Header.Get("X-Api-Key")
		if r.Header.Get("Authorization") != "Bearer "+key || string(payload) != `{"test":true}` {
			t.Error("credentials or replay body")
		}
		if key == "key-1" {
			w.WriteHeader(401)
			return
		}
		if key != "key-2" {
			t.Error("no refreshed key")
		}
		fmt.Fprint(w, "{}")
	}))
	defer server.Close()
	t.Setenv("TEST_SUBJECT", "test")
	id := WorkloadIdentity{Provider: fireworks.EnvTokenProvider("TEST_SUBJECT", "jwt")}
	svc, err := NewFiretitanServiceClient(FiretitanServiceClientOptions{BaseURL: server.URL + "/training/v1/serverless", WorkloadIdentity: &id})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		resp, err := svc.Fireworks.Post(context.Background(), "/test", map[string]bool{"test": true}, map[string]string{"Authorization": "Bearer "})
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
	}
	if exchanges.Load() != 2 {
		t.Fatal("uncached identity")
	}
	if TrainingTokenExchangeURL(DefaultFireworksAPIURL+"/training/v1/serverless") != "https://gateway.fireworks.ai/v1/oauth/token" {
		t.Fatal("wrong control plane")
	}
	if _, err = NewFiretitanServiceClient(FiretitanServiceClientOptions{APIKey: "conflict", WorkloadIdentity: &id}); err == nil {
		t.Fatal("accepted two credentials")
	}
}

func TestSamplerHandleUsesWorkerIdentity(t *testing.T) {
	var calls, exchanges atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/oauth/token" {
			fmt.Fprintf(w, `{"access_token":"key-%d","expires_in":3600}`, exchanges.Add(1))
			return
		}
		calls.Add(1)
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer server.Close()
	t.Setenv("FIREWORKS_BASE_URL", server.URL)
	t.Setenv("FIREWORKS_API_KEY", "unused")
	t.Setenv("TEST_SUBJECT", "test")
	id := WorkloadIdentity{Provider: fireworks.EnvTokenProvider("TEST_SUBJECT", "jwt")}
	source := NewFiretitanSamplingClientForDeployment("https://deployment.example.org", "model", "source-key")
	handle, err := source.GetSamplerHandle()
	if err != nil {
		t.Fatal(err)
	}
	restored, err := FiretitanSamplingClientFromHandleWithWorkloadIdentity(handle, id, nil)
	if err != nil {
		t.Fatal(err)
	}
	sampler := restored.DeploymentSampler
	if sampler.APIKey != "" || sampler.credentials.auth == nil {
		t.Fatal("worker inherited credentials")
	}
	for i := 0; i < 2; i++ {
		req, err := http.NewRequest(http.MethodGet, server.URL+"/test", nil)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := sampler.credentials.do(server.Client(), req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
	}
	if exchanges.Load() != 2 || calls.Load() != 3 {
		t.Fatal("repeated 401 exchange", exchanges.Load(), calls.Load())
	}
}

func TestTrainingControlPayloads(t *testing.T) {
	params := &DimuonParams{LearningRate: 0.25, EmitGradNormMetrics: "always"}
	msg, headers, err := wireRequest("optim_step", map[string]any{"model_id": "m", "seq_id": 1, "optimizer_params": params})
	if err != nil {
		t.Fatal(err)
	}
	d := msg.(*pb.OptimStepRequest).GetOptimizerParams().GetDimuon()
	if d.GetLearningRate() != 0.25 || d.GetBeta1() != 0.9 || d.GetEmitGradNormMetricsPolicy() != "always" || headers[modelHeader] != "m" {
		t.Fatal(d, headers)
	}
	msg, _, err = wireRequest("save_weights", map[string]any{"path": "step-1", "seq_id": 2, "overwrite": true})
	if err != nil || msg.(*pb.SaveWeightsRequest).GetPath() != "step-1" {
		t.Fatal(msg, err)
	}
	msg, headers, err = wireRequest("telemetry", map[string]any{"session_id": "s", "events": []any{map[string]any{"event": "GENERIC_EVENT", "event_name": "test", "severity": "INFO", "event_data": map[string]any{"count": 3}}}})
	if err != nil || headers[sessionHeader] != "s" || msg.(*pb.TelemetryRequest).Events[0].GetGeneric().EventData["count"] != "3" {
		t.Fatal(msg, err)
	}
	msg, headers, err = wireRequest("weight_sync", map[string]any{"model_id": "m", "session_id": "rdma", "hotload_headers": map[string]string{"h": "v"}})
	if err != nil || headers[sessionHeader] != "" || msg.(*pb.WeightSyncRequest).SessionId != "rdma" {
		t.Fatal(msg, err)
	}
}
