package sdk

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"net"
	"net/http"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/ZaguanLabs/fireworks-sdk-go"
)

var regexpTrainingSessionName = regexp.MustCompile(`^accounts/[^/]+/trainingSessions/ts-[A-Za-z0-9-]+$`)

// NativeTrainingRuntime negotiates the training protocol with each trainer.
type NativeTrainingRuntime struct {
	lossMu           sync.Mutex
	lossSequence     int64
	lossIDs          map[string]string
	sessionWire      trainerWire
	modelWires       sync.Map
	REST             *TrainingRestClient
	SessionID        string
	PollInterval     time.Duration
	mu               sync.Mutex
	modelSequence    int
	requestSequences map[string]int
}

func NewNativeTrainingRuntime(rest *TrainingRestClient, sessionID string) *NativeTrainingRuntime {
	return &NativeTrainingRuntime{REST: rest, SessionID: sessionID, PollInterval: time.Second, requestSequences: map[string]int{}}
}

type NativeTrainingError struct {
	RetryAfter *time.Duration
	Status     int
	RequestID  string
	Category   string
	Message    string
}

func (e *NativeTrainingError) Error() string {
	return fmt.Sprintf("training request failed (HTTP %d, category %s): %s", e.Status, e.Category, e.Message)
}

// Request is the low-level resource path. Additional request fields and all
// response fields are retained for the training protocol's extensible objects.
func (r *NativeTrainingRuntime) Request(ctx context.Context, method, operation string, body any) (map[string]any, error) {
	if r == nil || r.REST == nil {
		return nil, fmt.Errorf("native training runtime requires a REST client")
	}
	if strings.ContainsAny(operation, ".?#") || strings.HasPrefix(operation, "/") || strings.HasSuffix(operation, "/") || operation == "" {
		return nil, fmt.Errorf("invalid training operation")
	}
	if method == http.MethodPost && operation == "retrieve_future" {
		m, _ := body.(map[string]any)
		return r.pollFuture(ctx, body, 45*time.Second, r.route(operation, stringFromAny(m["model_id"])).version.Load() == 2, "")
	}
	m, _ := body.(map[string]any)
	out, _, err := r.callTrainer(ctx, method, operation, body, "", r.route(operation, stringFromAny(m["model_id"])))
	return out, err
}
func (r *NativeTrainingRuntime) requestJSON(ctx context.Context, method, operation string, body any, headers map[string]string) (map[string]any, error) {
	var response *http.Response
	var err error
	if method == http.MethodGet {
		response, err = r.REST.Get(ctx, "/api/v1/"+operation, headers)
	} else {
		timeout := HTTPWriteTimeout
		if fields, ok := body.(map[string]any); ok && operation == "create_sampling_session" && fields["model_path"] != nil {
			timeout = 150 * time.Second
		}
		response, err = r.REST.request(ctx, method, "/api/v1/"+operation, body, headers, timeout)
	}
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	data, err := io.ReadAll(response.Body)
	if err != nil {
		return nil, err
	}
	return decodeTrainingResponse(response, data)
}

// ReadWeightsInfo returns checkpoint configuration from the serverless metadata API.
func (r *NativeTrainingRuntime) ReadWeightsInfo(ctx context.Context, path string) (WeightsInfo, error) {
	if strings.TrimSpace(path) == "" {
		return WeightsInfo{}, fmt.Errorf("checkpoint path is required")
	}
	result, err := r.Request(ctx, http.MethodPost, "weights_info", map[string]string{"tinker_path": path})
	if err != nil {
		return WeightsInfo{}, err
	}
	var info struct {
		WeightsInfo
		OptimizerConfig *struct {
			Type OptimizerFamily `json:"type"`
		} `json:"optimizer_config"`
	}
	data, err := json.Marshal(result)
	if err != nil {
		return WeightsInfo{}, err
	}
	if err := json.Unmarshal(data, &info); err != nil {
		return WeightsInfo{}, err
	}
	if info.OptimizerConfig != nil {
		info.WeightsInfo.Optimizer = info.OptimizerConfig.Type
	}
	return info.WeightsInfo, nil
}

func decodeTrainingResponse(response *http.Response, data []byte) (map[string]any, error) {
	var result map[string]any
	if len(data) > 0 {
		if err := json.Unmarshal(data, &result); err != nil && response.StatusCode >= 200 && response.StatusCode < 300 {
			return nil, fmt.Errorf("invalid training response: %w", err)
		}
	}
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		if refusal := tierRefusal(data, response.StatusCode); refusal != nil {
			return nil, refusal
		}
		return result, &NativeTrainingError{Status: response.StatusCode, RequestID: response.Header.Get("X-Request-Id"), Message: ParseAPIErrorBody(data), RetryAfter: ParseRetryAfter(response)}
	}
	if result == nil {
		return nil, fmt.Errorf("training response must be an object")
	}
	return result, nil
}

// A large future may download for longer than the header or per-read timeout.
func (r *NativeTrainingRuntime) retrieveFuture(ctx context.Context, body any, idle time.Duration) (map[string]any, error) {
	return r.pollFuture(ctx, body, idle, false, "")
}
func (r *NativeTrainingRuntime) readFuture(ctx context.Context, path string, headers map[string]string, payload []byte, idle time.Duration, v2 bool, operation string) (map[string]any, error) {
	attempt, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	req, err := http.NewRequestWithContext(attempt, http.MethodPost, r.REST.BaseURL()+path, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header = r.REST.Headers(headers)
	client := *r.REST.httpClient
	client.Timeout = 0
	timer := time.AfterFunc(idle, func() { cancel(context.DeadlineExceeded) })
	defer timer.Stop()
	resp, err := r.REST.credentials.do(&client, req)
	if err != nil {
		if cause := context.Cause(attempt); cause != nil {
			return nil, cause
		}
		return nil, err
	}
	defer resp.Body.Close()
	var data bytes.Buffer
	buffer := make([]byte, 32*1024)
	for {
		timer.Reset(idle)
		n, err := resp.Body.Read(buffer)
		if n > 0 {
			data.Write(buffer[:n])
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			if cause := context.Cause(attempt); cause != nil {
				return nil, cause
			}
			return nil, err
		}
	}
	r.REST.freeTierNotice.observe(resp.StatusCode, resp.Header, data.Bytes())
	if v2 {
		return decodeProtobuf(resp, data.Bytes(), "retrieve_future", operation)
	}
	return decodeTrainingResponse(resp, data.Bytes())
}

func futureBackoff(retries int, retryAfter *time.Duration) time.Duration {
	base := min(500*time.Millisecond<<min(retries, 10), 30*time.Second)
	delay := time.Duration(float64(base) * (1 - 0.25*rand.Float64()))
	if retryAfter != nil {
		delay = max(delay, min(*retryAfter, time.Minute))
	}
	return delay
}

func (r *NativeTrainingRuntime) submit(ctx context.Context, operation string, body map[string]any) (map[string]any, error) {
	return r.submitTier(ctx, operation, body, "")
}
func (r *NativeTrainingRuntime) submitTier(ctx context.Context, operation string, body map[string]any, tier TrainingTier) (map[string]any, error) {
	if r == nil || r.REST == nil {
		return nil, fmt.Errorf("native training runtime requires a REST client")
	}
	route := r.route(operation, stringFromAny(body["model_id"]))
	result, v2, err := r.callTrainer(ctx, http.MethodPost, operation, body, tier, route)
	if err != nil {
		return nil, err
	}
	if operation == "create_model" && isServerlessGatewayURL(r.REST.BaseURL()) {
		defer func() {
			if id := stringFromAny(result["model_id"]); id != "" {
				r.modelWires.Store(id, route)
			}
		}()
	}
	var progress trainingProgress
	id, _ := result["request_id"].(string)
	if id == "" {
		return result, nil
	}
	model, _ := body["model_id"].(string)
	allowMetadata := true
	badRequests, connectionErrors := 0, 0
	for {
		poll := map[string]any{"request_id": id, "allow_metadata_only": allowMetadata}
		if model != "" {
			poll["model_id"] = model
		}
		result, err = r.pollFuture(ctx, poll, 45*time.Second, v2, operation)
		if err == nil {
			progress.log(operation, id, body, result)
		}
		delay := r.PollInterval
		if delay <= 0 {
			delay = time.Second
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		var failure *NativeTrainingError
		var networkFailure net.Error
		var retryAfter *time.Duration
		backoff := false
		switch {
		case errors.As(err, &failure):
			retryAfter = failure.RetryAfter
			switch {
			case failure.Status == 408:
				badRequests = 0
				delay = 0
				progress.log(operation, id, body, result)
			case failure.Status >= 500 && failure.Status < 600:
				backoff = true
			case failure.Status == 429 || (failure.Status == 409 && ShouldRetryServerlessCapacity409(r.REST.BaseURL()+"/api/v1/retrieve_future", []byte(failure.Message), r.REST.serverlessSupervised409Retry.Load())):
				backoff = true
			case failure.Status == 400 && badRequests < 3:
				badRequests++
			default:
				return nil, err
			}
		case errors.As(err, &networkFailure), errors.Is(err, io.ErrUnexpectedEOF):
			backoff = true
		case err != nil:
			return nil, err
		case result["status"] == "complete_metadata":
			if !allowMetadata {
				return nil, fmt.Errorf("repeated metadata-only response for %s", id)
			}
			allowMetadata = false
		case result["type"] != "try_again":
			if message, exists := result["error"]; exists {
				data, _ := json.Marshal(result)
				if refusal := tierRefusal(data, 200); refusal != nil {
					return nil, refusal
				}
				return nil, &NativeTrainingError{Status: 200, RequestID: id, Category: stringFromAny(result["category"]), Message: fmt.Sprint(message)}
			}
			return result, nil
		}
		if backoff {
			delay = futureBackoff(connectionErrors, retryAfter)
			connectionErrors++
		} else {
			connectionErrors = 0
		}
		timer := time.NewTimer(delay)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		case <-timer.C:
		}
	}
}
func (r *NativeTrainingRuntime) nextSequence(model string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.requestSequences[model]++
	return r.requestSequences[model]
}
func decodeNativeResult[T any](result map[string]any, err error) (T, error) {
	var value T
	if err != nil {
		return value, err
	}
	data, err := json.Marshal(result)
	if err != nil {
		return value, err
	}
	err = json.Unmarshal(data, &value)
	return value, err
}

func (r *NativeTrainingRuntime) CreateModel(ctx context.Context, config FiretitanProvisioningConfig, metadata map[string]string) (CreateModelResponse, error) {
	if err := config.TrainingTier.validate(); err != nil {
		return CreateModelResponse{}, err
	}
	if config.TrainingTier != "" && !isServerlessGatewayURL(r.REST.BaseURL()) {
		return CreateModelResponse{}, fmt.Errorf("training tier is only supported for serverless training")
	}
	r.mu.Lock()
	if r.SessionID == "" {
		result, err := r.Request(ctx, http.MethodPost, "create_session", map[string]any{"type": "create_session", "tags": []string{}, "user_metadata": nil, "sdk_version": fireworks.Version})
		if err != nil {
			r.mu.Unlock()
			return CreateModelResponse{}, err
		}
		r.SessionID = stringFromAny(result["session_id"])
		if r.SessionID == "" {
			r.mu.Unlock()
			return CreateModelResponse{}, fmt.Errorf("create_session omitted session_id")
		}
	}
	sequence := r.modelSequence
	r.modelSequence++
	session := r.SessionID
	r.mu.Unlock()
	body := config.CreateModelRequestBody(session, sequence, metadata)
	body["type"] = "create_model"
	if config.ForwardOnly && config.LoraRank == 0 {
		delete(body, "lora_config")
		body["base_only"] = true
	} else if config.LoraRank == 0 {
		body["lora_config"] = nil
	}
	return decodeNativeResult[CreateModelResponse](r.submitTier(ctx, "create_model", body, config.TrainingTier))
}
func (r *NativeTrainingRuntime) Forward(ctx context.Context, options ForwardBackwardOptions) (ForwardBackwardOutput, error) {
	return r.compute(ctx, "forward", options)
}
func (r *NativeTrainingRuntime) ForwardBackward(ctx context.Context, options ForwardBackwardOptions) (ForwardBackwardOutput, error) {
	return r.compute(ctx, "forward_backward", options)
}
func (r *NativeTrainingRuntime) compute(ctx context.Context, op string, options ForwardBackwardOptions) (ForwardBackwardOutput, error) {
	normalized, err := normalizeLossValue(options.LossFnConfig)
	if err != nil {
		return ForwardBackwardOutput{}, err
	}
	options.LossFnConfig, _ = normalized.(map[string]any)
	body := options.RequestBody()
	if op == "forward" {
		body = options.ForwardRequestBody()
	}
	// Allocate a sequence only after validation. A gap stalls the trainer.
	delete(body, "seq_id")
	result, err := r.submit(ctx, op, body)
	if err != nil {
		return ForwardBackwardOutput{}, err
	}
	outputs, ok := result["loss_fn_outputs"].([]map[string]TensorData)
	if !ok {
		return decodeNativeResult[ForwardBackwardOutput](result, nil)
	}
	// Do not re-encode protobuf results as JSON. Log probabilities may be -Inf.
	metrics, _ := result["metrics"].(map[string]float64)
	out := ForwardBackwardOutput{LossFnOutputType: stringFromAny(result["loss_fn_output_type"]), Metrics: metrics, LossFnOutputs: make([]map[string]any, len(outputs))}
	for i, tensors := range outputs {
		row := map[string]any{}
		for name, tensor := range tensors {
			m := map[string]any{"dtype": tensor.DType, "data": tensor.Data}
			if tensor.Shape != nil {
				m["shape"] = tensor.Shape
			}
			row[name] = m
		}
		out.LossFnOutputs[i] = row
	}
	return out, nil
}
func (r *NativeTrainingRuntime) OptimStep(ctx context.Context, options OptimStepOptions) (map[string]any, error) {
	if options.OptimizerParams != nil {
		if options.AdamParams != nil {
			return nil, fmt.Errorf("provide one set of optimizer step parameters")
		}
		if err := validateDimuonParams(options.OptimizerParams); err != nil {
			return nil, err
		}
	}
	body := map[string]any{"type": "optim_step", "model_id": options.ModelID}
	if options.OptimizerParams != nil {
		body["optimizer_params"] = options.OptimizerParams
	} else {
		body["adam_params"] = options.AdamParams
	}
	if options.GradAccumulationNormalization != "" {
		body["grad_accumulation_normalization"] = options.GradAccumulationNormalization
	}
	if options.EmitGradNormMetrics != nil {
		body["emit_grad_norm_metrics"] = options.EmitGradNormMetrics
	}
	return r.submit(ctx, "optim_step", body)
}
func (r *NativeTrainingRuntime) UnloadModel(ctx context.Context, model string, _ int) (map[string]any, error) {
	return r.submit(ctx, "unload_model", map[string]any{"type": "unload_model", "model_id": model, "seq_id": r.nextSequence(model)})
}
func (r *NativeTrainingRuntime) WeightSync(ctx context.Context, request map[string]any) (WeightSyncResponse, error) {
	body := cloneAnyMap(request)
	model, _ := body["model_id"].(string)
	body["seq_id"] = r.nextSequence(model)
	return decodeNativeResult[WeightSyncResponse](r.submit(ctx, "weight_sync", body))
}

type NativeTrainingModel struct {
	runtime           *NativeTrainingRuntime
	ModelID           string
	SnapshotSessionID string
}

func (r *NativeTrainingRuntime) ForModel(model string) *NativeTrainingModel {
	id, err := GenerateSessionID()
	if err != nil {
		id = fmt.Sprintf("%x", time.Now().UnixNano())
	}
	return &NativeTrainingModel{runtime: r, ModelID: model, SnapshotSessionID: id}
}
func (m *NativeTrainingModel) SaveState(ctx context.Context, name string, options SaveStateOptions) (SaveStateResult, error) {
	if options.TTLSeconds != nil {
		return SaveStateResult{}, fmt.Errorf("Fireworks does not support checkpoint ttl_seconds")
	}
	result, err := m.runtime.submit(ctx, "save_weights", map[string]any{"type": "save_weights", "model_id": m.ModelID, "path": name, "seq_id": m.runtime.nextSequence(m.ModelID), "overwrite": options.Overwrite})
	if err != nil {
		return SaveStateResult{}, err
	}
	return SaveStateResult{Name: name, Path: stringFromAny(result["path"])}, nil
}
func (m *NativeTrainingModel) load(ctx context.Context, path string, optimizer bool) error {
	_, err := m.runtime.submit(ctx, "load_weights", map[string]any{"type": "load_weights", "model_id": m.ModelID, "path": path, "optimizer": optimizer, "seq_id": m.runtime.nextSequence(m.ModelID)})
	return err
}
func (m *NativeTrainingModel) LoadState(ctx context.Context, path string) error {
	return m.load(ctx, path, false)
}
func (m *NativeTrainingModel) LoadStateWithOptimizer(ctx context.Context, path string) error {
	return m.load(ctx, path, true)
}
func (m *NativeTrainingModel) LoadAdapter(ctx context.Context, options LoadAdapterOptions) (LoadAdapterResponse, error) {
	adapter, err := adapterResource(options.AdapterPath)
	if err != nil {
		return LoadAdapterResponse{}, err
	}
	return decodeNativeResult[LoadAdapterResponse](m.runtime.submit(ctx, "load_adapter", map[string]any{"model_id": m.ModelID, "adapter_path": adapter, "seq_id": m.runtime.nextSequence(m.ModelID)}))
}
func (m *NativeTrainingModel) SaveWeightsForSamplerExt(ctx context.Context, name string, options SaveWeightsForSamplerOptions) (SaveSamplerResult, error) {
	if options.TTL != 0 {
		return SaveSamplerResult{}, fmt.Errorf("Fireworks does not support checkpoint ttl_seconds")
	}
	rounding, err := ResolveExportRounding(SamplerCheckpointType(options.CheckpointType), options.ExportRounding)
	if err != nil {
		return SaveSamplerResult{}, err
	}
	snapshot := QualifySnapshotName(m.SnapshotSessionID, name)
	body := map[string]any{"type": "save_weights_for_sampler", "model_id": m.ModelID, "path": snapshot, "seq_id": m.runtime.nextSequence(m.ModelID)}
	if options.CheckpointType != "" {
		body["checkpoint_type"] = options.CheckpointType
	}
	if rounding != "" {
		body["export_rounding"] = rounding
	}
	if options.ExportPrecision != "" {
		body["export_precision"] = options.ExportPrecision
	}
	if options.Metadata != nil {
		body["metadata"] = options.Metadata
	}
	result, err := m.runtime.submit(ctx, "save_weights_for_sampler", body)
	if err != nil {
		return SaveSamplerResult{}, err
	}
	return SaveSamplerResult{Path: stringFromAny(result["path"]), SnapshotName: snapshot}, nil
}

func (c *FiretitanServiceClient) DeleteTrainingSession(ctx context.Context) error {
	if c == nil || c.TrainingSessionID() == "" {
		return nil
	}
	name := c.TrainingSessionName(ctx)
	if name == "" {
		return fmt.Errorf("cannot resolve training-session account")
	}
	return c.Fireworks.DeleteTrainingSession(ctx, name)
}
func (c *FireworksClient) DeleteTrainingSession(ctx context.Context, name string) error {
	if !regexpTrainingSessionName.MatchString(name) {
		return fmt.Errorf("training session name must be accounts/<account>/trainingSessions/<session>")
	}
	response, err := c.Delete(ctx, "/v1/"+name, nil)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode == 404 || response.StatusCode >= 200 && response.StatusCode < 300 {
		return nil
	}
	body, _ := io.ReadAll(response.Body)
	return &NativeTrainingError{Status: response.StatusCode, Message: ParseAPIErrorBody(body)}
}

func (r *NativeTrainingRuntime) HealthCheck(ctx context.Context) (map[string]any, error) {
	return r.Request(ctx, http.MethodGet, "healthz", nil)
}
func (r *NativeTrainingRuntime) GetServerCapabilities(ctx context.Context) (ServerCapabilitiesResponse, error) {
	if isServerlessGatewayURL(r.REST.BaseURL()) {
		return ServerCapabilitiesResponse{}, fmt.Errorf("serverless endpoints do not expose server-wide capabilities; use model-creation capabilities")
	}
	return decodeNativeResult[ServerCapabilitiesResponse](r.Request(ctx, http.MethodGet, "get_server_capabilities", nil))
}
func (r *NativeTrainingRuntime) AuthToken(ctx context.Context) (map[string]any, error) {
	return r.Request(ctx, http.MethodPost, "auth/token", map[string]any{})
}
func (r *NativeTrainingRuntime) ClientConfig(ctx context.Context, body any) (map[string]any, error) {
	return r.Request(ctx, http.MethodPost, "client/config", body)
}
func (r *NativeTrainingRuntime) SessionHeartbeat(ctx context.Context) (map[string]any, error) {
	return r.Request(ctx, http.MethodPost, "session_heartbeat", map[string]any{"session_id": r.SessionID, "type": "session_heartbeat"})
}
func (r *NativeTrainingRuntime) CreateSamplingSession(ctx context.Context, body map[string]any) (map[string]any, error) {
	return r.Request(ctx, http.MethodPost, "create_sampling_session", body)
}
func (r *NativeTrainingRuntime) Sample(ctx context.Context, body map[string]any) (map[string]any, error) {
	return r.submit(ctx, "asample", body)
}
func (r *NativeTrainingRuntime) GetInfo(ctx context.Context, model string) (map[string]any, error) {
	return r.Request(ctx, http.MethodPost, "get_info", map[string]any{"model_id": model, "type": "get_info"})
}
func (r *NativeTrainingRuntime) SendTelemetry(ctx context.Context, body any) (map[string]any, error) {
	return r.Request(ctx, http.MethodPost, "telemetry", body)
}
