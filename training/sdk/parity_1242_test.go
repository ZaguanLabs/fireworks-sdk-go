package sdk

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func Test1242WeightsInfoAndDiMuonWire(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
			http.Error(w, "read body", http.StatusBadRequest)
			return
		}
		switch r.URL.Path {
		case "/api/v1/weights_info":
			if string(data) != `{"tinker_path":"tinker://checkpoint"}` {
				t.Errorf("unexpected weights request: %s", data)
			}
			fmt.Fprint(w, `{"base_model":"accounts/sample/models/base","is_lora":true,"lora_rank":8,"optimizer_config":{"type":"dimuon"}}`)
		case "/api/v1/optim_step":
			var request map[string]json.RawMessage
			if err := json.Unmarshal(data, &request); err != nil {
				t.Error(err)
			}
			if request["adam_params"] != nil || !strings.Contains(string(request["optimizer_params"]), `"learning_rate":0`) ||
				!strings.Contains(string(request["optimizer_params"]), `"type":"dimuon"`) {
				t.Errorf("unexpected optimizer request: %s", data)
			}
			fmt.Fprint(w, `{"metrics":{}}`)
		default:
			t.Errorf("unexpected route: %s", r.URL)
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	runtime := NewNativeTrainingRuntime(NewTrainingRestClient("test", server.URL), "")
	info, err := runtime.ReadWeightsInfo(context.Background(), "tinker://checkpoint")
	if err != nil || info.Optimizer != OptimizerDiMuon || !info.IsLora || info.LoraRank == nil || *info.LoraRank != 8 {
		t.Fatalf("unexpected checkpoint metadata: %+v %v", info, err)
	}
	cfg := FiretitanProvisioningConfig{Optimizer: OptimizerDiMuon, BaseModel: info.BaseModel, LoraRank: *info.LoraRank}
	request := cfg.CreateModelRequestBody("test-session", 1, nil)
	if request["optimizer_config"].(map[string]any)["type"] != "dimuon" {
		t.Fatalf("unexpected model request: %v", request)
	}
	if _, err := runtime.OptimStep(context.Background(), OptimStepOptions{ModelID: "test-model", OptimizerParams: &DimuonParams{}}); err != nil {
		t.Fatal(err)
	}
}

type timedCompletionStream struct {
	now    *time.Time
	chunks []string
	delays []time.Duration
}

func (r *timedCompletionStream) Read(p []byte) (int, error) {
	if len(r.chunks) == 0 {
		return 0, io.EOF
	}
	n := copy(p, r.chunks[0])
	if n != len(r.chunks[0]) {
		return 0, io.ErrShortBuffer
	}
	*r.now = r.now.Add(r.delays[0])
	r.chunks, r.delays = r.chunks[1:], r.delays[1:]
	return n, nil
}

func Test1242CompletionFirstTokenMeasuredDuringSplitCRLFStream(t *testing.T) {
	started := time.Unix(100, 0)
	now := started
	stream := &timedCompletionStream{
		now: &now,
		chunks: []string{
			"data: {\"id\":\"test\",\"choices\":[{\"text\":\"x\",\"token_ids\":[8],\"prompt_token_ids\":[1]}]}\r",
			"\n\r\n",
			"data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\r\n\r\ndata: [DONE]\r\n\r\n",
		},
		delays: []time.Duration{time.Second, time.Second, 8 * time.Second},
	}
	sampler := NewDeploymentSampler("", "", "", WithDeploymentSamplerClock(func() time.Time { return now }, nil))
	_, metrics, err := sampler.readStreamResponse(stream, nil, started)
	if err != nil || metrics.ClientTTFT == nil || *metrics.ClientTTFT != 2 {
		t.Fatalf("unexpected first-token timing: %+v %v", metrics, err)
	}
}

func Test1242LegacyLogprobsOnlyForNeutralSampling(t *testing.T) {
	completion := SampledCompletion{InferenceLogprobs: []float64{-0.5}}
	for key, value := range map[string]any{
		"min_p": 0.1, "repetition_penalty": 1.2, "ignore_eos": true, "grammar": "example",
		"response_format": map[string]string{"type": "json_object"},
	} {
		if _, _, err := firetitanBehaviorLogprobs(completion, 1, map[string]any{key: value}); err == nil {
			t.Errorf("raw logprob accepted with %s=%v", key, value)
		}
	}
	logprobs, fallback, err := firetitanBehaviorLogprobs(completion, 1, map[string]any{"top_p": float64(1), "top_k": 0})
	if err != nil || !fallback || len(logprobs) != 1 || logprobs[0] != -0.5 {
		t.Fatalf("legacy neutral path returned %v %v %v", logprobs, fallback, err)
	}
}
