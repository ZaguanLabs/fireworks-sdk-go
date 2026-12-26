package sdk

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	pb "github.com/ZaguanLabs/fireworks-sdk-go/training/sdk/internal/wire"
	"google.golang.org/protobuf/proto"
)

const (
	protobufType   = "application/x-protobuf"
	acceptTraining = "X-Fireworks-Accept-Training-Api"
	requestHeader  = "X-Fireworks-Request-Id"
	modelHeader    = "X-Fireworks-Model-Id"
	sessionHeader  = "X-Fireworks-Training-Session"
)

type trainingWireBytes []byte
type trainerWire struct{ version atomic.Uint32 }

func isProtobuf(h http.Header) bool {
	media, _, _ := strings.Cut(h.Get("Content-Type"), ";")
	return strings.EqualFold(strings.TrimSpace(media), protobufType)
}

func trainingRefusal(resp *http.Response, data []byte) *FreeTierError {
	if !isProtobuf(resp.Header) {
		return tierRefusal(data, resp.StatusCode)
	}
	var e pb.Error
	if proto.Unmarshal(data, &e) == nil && IsFreeTierReason(strings.ToUpper(e.ErrorClass)) {
		return &FreeTierError{&TrainingAPIError{Message: e.Message, StatusCode: resp.StatusCode, Reason: strings.ToUpper(e.ErrorClass)}}
	}
	return nil
}

// Dedicated trainers share a session route. A gateway can route each model to
// a different trainer, so its create_model probe must not pin the next model.
func (r *NativeTrainingRuntime) route(op, model string) *trainerWire {
	if !isServerlessGatewayURL(r.REST.BaseURL()) {
		return &r.sessionWire
	}
	if op == "create_model" {
		return &trainerWire{}
	}
	if model == "" {
		return &r.sessionWire
	}
	state, _ := r.modelWires.LoadOrStore(model, &trainerWire{})
	return state.(*trainerWire)
}

func (r *NativeTrainingRuntime) callTrainer(ctx context.Context, method, op string, body any, tier TrainingTier, route *trainerWire) (map[string]any, bool, error) {
	headers := map[string]string{acceptTraining: "v2"}
	if tier != "" {
		headers[TrainingTierHeader] = string(tier)
	}
	v1 := func() (map[string]any, error) {
		if op == "create_custom_loss" {
			return nil, fmt.Errorf("custom loss registration requires v2")
		}
		if op == "forward" || op == "forward_backward" {
			m, _ := body.(map[string]any)
			input, _ := m[op+"_input"].(map[string]any)
			data, _ := input["data"].([]TrainingDatum)
			for _, d := range data {
				if d.Advantage != nil || d.ModelInput["rollout_tokens_references"] != nil {
					return nil, fmt.Errorf("rollout references and scalar advantages require Training API v2")
				}
			}
			if fmt.Sprint(input["loss_fn"]) == "custom" {
				return nil, fmt.Errorf("custom loss graphs require Training API v2")
			}
		}
		if needsSequence(op, body) {
			if _, err := json.Marshal(body); err != nil {
				return nil, err
			}
			r.assignSequence(body)
		}
		return r.requestJSON(ctx, method, op, body, headers)
	}
	if trainingMessage(op) == nil && op != "get_server_capabilities" && op != "list_checkpoints" {
		out, err := v1()
		return out, false, err
	}
	version := route.version.Load()
	if op == "forward" || op == "forward_backward" {
		m, _ := body.(map[string]any)
		input, _ := m[op+"_input"].(map[string]any)
		config, _ := input["loss_fn_config"].(map[string]any)
		switch config["output"] {
		case "embedding", "projection", "cos_similarity_matrix", "contrastive_loss":
			if version != 2 {
				result, err := v1()
				var failure *NativeTrainingError
				if !errors.As(err, &failure) || failure.Status != 426 {
					return result, false, err
				}
				route.version.Store(2)
			}
			return nil, true, &V2UnsupportedError{"embedding outputs"}
		}
	}
	probe := version == 0 && (op == "create_session" || op == "create_model")
	var unsupported *V2UnsupportedError
	if version == 2 || probe {
		result, protobuf, err := r.callProtobuf(ctx, method, op, body, headers)
		var failure *NativeTrainingError
		var network net.Error
		switch {
		case err == nil || protobuf:
			route.version.Store(2)
			return result, true, err
		case errors.As(err, &failure) && (failure.Status == 404 || failure.Status == 405 || failure.Status == 415):
			route.version.Store(1)
		case probe && errors.As(err, &unsupported):
		// Only this request needs JSON. A later model can still probe.
		case probe && ctx.Err() == nil && errors.As(err, &network):
			route.version.Store(1)
		default:
			return nil, false, err
		}
	}
	result, err := v1()
	var failure *NativeTrainingError
	if !errors.As(err, &failure) || failure.Status != http.StatusUpgradeRequired {
		return result, false, err
	}
	route.version.Store(2)
	if unsupported != nil {
		return nil, true, unsupported
	}
	result, _, err = r.callProtobuf(ctx, method, op, body, headers)
	return result, true, err
}

func needsSequence(op string, body any) bool {
	m, ok := body.(map[string]any)
	return ok && m["seq_id"] == nil && (op == "forward" || op == "forward_backward" || op == "optim_step")
}

func (r *NativeTrainingRuntime) assignSequence(body any) int64 {
	m := body.(map[string]any)
	id := r.nextSequence(stringFromAny(m["model_id"]))
	m["seq_id"] = id
	return int64(id)
}

func (r *NativeTrainingRuntime) callProtobuf(ctx context.Context, method, op string, body any, extra map[string]string) (map[string]any, bool, error) {
	msg, h, err := wireRequest(op, body)
	if err != nil {
		return nil, false, err
	}
	if needsSequence(op, body) {
		seq := r.assignSequence(body)
		switch m := msg.(type) {
		case *pb.OptimStepRequest:
			m.SeqId = seq
		case *pb.TrainingRequest:
			m.SeqId = seq
		}
	}
	for key, val := range extra {
		h[key] = val
	}
	h["Content-Type"] = protobufType
	h["Accept"] = protobufType
	var payload any
	if msg != nil {
		b, err := proto.Marshal(msg)
		if err != nil {
			return nil, false, err
		}
		payload = trainingWireBytes(b)
	}
	resp, err := r.REST.request(ctx, method, "/api/v2/"+op, payload, h, HTTPWriteTimeout)
	if err != nil {
		return nil, false, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, false, err
	}
	result, err := decodeProtobuf(resp, data, op, "")
	return result, isProtobuf(resp.Header), err
}

func decodeProtobuf(resp *http.Response, data []byte, op, expected string) (map[string]any, error) {
	h := resp.Header
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		if !isProtobuf(h) {
			return decodeTrainingResponse(resp, data)
		}
		var e pb.Error
		if err := proto.Unmarshal(data, &e); err != nil {
			return nil, fmt.Errorf("malformed training error: %w", err)
		}
		return nil, wireError(&e, h, resp.StatusCode)
	}
	if !isProtobuf(h) {
		return nil, fmt.Errorf("%s expected %s, got %q", op, protobufType, h.Get("Content-Type"))
	}
	var msg proto.Message
	switch op {
	case "create_custom_loss":
		msg = &pb.CreateCustomLossResponse{}
	case "create_session":
		msg = &pb.CreateSessionResponse{}
	case "get_info":
		msg = &pb.GetInfoResponse{}
	case "session_heartbeat":
		msg = &pb.SessionHeartbeatResponse{}
	case "telemetry":
		msg = &pb.TelemetryResponse{}
	case "get_server_capabilities":
		msg = &pb.ServerCapabilities{}
	case "list_checkpoints":
		msg = &pb.CheckpointList{}
	case "retrieve_future":
		msg = &pb.FutureResponse{}
	default:
		msg = &pb.SubmitResponse{}
	}
	if err := proto.Unmarshal(data, msg); err != nil {
		return nil, fmt.Errorf("malformed %s: %w", op, err)
	}
	switch m := msg.(type) {
	case *pb.SubmitResponse:
		id := h.Get(requestHeader)
		if id == "" {
			return nil, fmt.Errorf("%s omitted %s", op, requestHeader)
		}
		return map[string]any{"request_id": id}, nil
	case *pb.FutureResponse:
		return decodeFuture(m, h, expected)
	case *pb.CreateSessionResponse:
		if m.SessionId == "" {
			return nil, fmt.Errorf("create_session omitted session_id")
		}
	case *pb.ServerCapabilities:
		models := make([]map[string]any, 0, len(m.SupportedModels))
		for _, name := range m.SupportedModels {
			models = append(models, map[string]any{"model_name": name, "max_context_length": m.MaxRequestSeqLen})
		}
		return map[string]any{"supported_models": models, "supports_custom_loss_graph": m.GetSupportsCustomLossGraph()}, nil
	case *pb.GetInfoResponse:
		tokenizer, _, _ := strings.Cut(m.TokenizerId, ":")
		return map[string]any{"type": "get_info", "supports_custom_loss_graph": m.GetLossCapabilities().GetSupportsCustomLossGraph(), "supports_rollout_tokens_references": m.SupportsRolloutTokensReferences, "model_id": m.ModelId, "model_name": m.ModelName, "is_lora": m.IsLora, "lora_rank": m.LoraRank, "model_data": map[string]any{"arch": m.Architecture, "model_name": m.ModelName, "tokenizer_id": tokenizer}}, nil
	case *pb.SessionHeartbeatResponse:
		return map[string]any{"type": "session_heartbeat"}, nil
	case *pb.TelemetryResponse:
		return map[string]any{"status": "accepted"}, nil
	}
	return wireObject(msg)
}

func wireError(e *pb.Error, h http.Header, status int) error {
	reason := strings.ToUpper(e.ErrorClass)
	if IsFreeTierReason(reason) {
		return &FreeTierError{&TrainingAPIError{Message: e.Message, Reason: reason, StatusCode: status}}
	}
	category := h.Get("X-Fireworks-Error-Category")
	if category == "" {
		category = e.Category
	}
	return &NativeTrainingError{Status: status, RequestID: h.Get(requestHeader), Category: category, Message: e.Message, RetryAfter: ParseRetryAfter(&http.Response{Header: h})}
}

func decodeFuture(m *pb.FutureResponse, h http.Header, expected string) (map[string]any, error) {
	reflection := m.ProtoReflect()
	field := reflection.WhichOneof(reflection.Descriptor().Oneofs().ByName("outcome"))
	if field == nil {
		return nil, fmt.Errorf("future response omitted outcome")
	}
	kind := string(field.Name())
	state := "done"
	if kind == "pending" || kind == "metadata" || kind == "error" {
		state = kind
	}
	if header := h.Get("X-Fireworks-Future-State"); header != "" && header != state {
		return nil, fmt.Errorf("future state %q conflicts with %s", header, kind)
	}
	switch kind {
	case "pending":
		pending := m.GetPending()
		out := map[string]any{"type": "try_again", "progress": pending.Progress, "checkpoint_loading": pending.CheckpointLoading, "message": pending.Message}
		if q := pending.QueueSnapshot; q != nil {
			snapshot := map[string]any{"running": q.Running}
			if q.EstimatedWaitSeconds != nil {
				snapshot["estimated_wait_seconds"] = *q.EstimatedWaitSeconds
			}
			out["queue_snapshot"] = snapshot
		}
		return out, nil
	case "metadata":
		return map[string]any{"status": "complete_metadata", "response_payload_size": m.GetMetadata().ResponsePayloadSize}, nil
	}
	if expected != "" {
		if op := h.Get("X-Fireworks-Future-Op"); op != "" && op != expected {
			return nil, fmt.Errorf("future for %s answered as %s", expected, op)
		}
		if expected == "forward" || expected == "forward_backward" {
			expected = "training"
		}
		if kind != "error" && kind != expected {
			return nil, fmt.Errorf("future for %s returned %s", expected, kind)
		}
	}
	switch kind {
	case "error":
		return nil, wireError(m.GetError(), h, 200)
	case "training":
		t := m.GetTraining()
		outputs := make([]map[string]TensorData, len(t.Outputs))
		for i, out := range t.Outputs {
			outputs[i] = map[string]TensorData{}
			for k, v := range out.Tensors {
				tensor, err := decodeTensor(v)
				if err != nil {
					return nil, fmt.Errorf("outputs[%d][%s]: %w", i, k, err)
				}
				outputs[i][k] = tensor
			}
		}
		return map[string]any{"loss_fn_output_type": t.LossFnOutputType, "loss_fn_outputs": outputs, "metrics": t.Metrics}, nil
	case "create_model":
		model := h.Get(modelHeader)
		if model == "" {
			return nil, fmt.Errorf("create_model omitted %s", modelHeader)
		}
		c := m.GetCreateModel()
		fields, err := wireObject(c.LossCapabilities)
		if err != nil {
			return nil, err
		}
		fields["type"] = kind
		fields["model_id"] = model
		fields["supports_router_replay"] = c.SupportsRouterReplay
		fields["supports_rollout_tokens_references"] = c.SupportsRolloutTokensReferences
		fields["supports_rdma_weight_sync"] = c.SupportsRdmaWeightSync
		fields["rdma_weight_sync_enabled"] = c.RdmaWeightSyncEnabled
		if c.R3StoreId != "" {
			fields["routing_matrix_format"] = "parquet_v1"
			fields["r3_store_id"] = c.R3StoreId
		}
		return fields, nil
	case "optim_step":
		return map[string]any{"metrics": m.GetOptimStep().Metrics}, nil
	case "weight_sync":
		result := m.GetWeightSync()
		return map[string]any{"version": result.Version, "optimizer_version": result.OptimizerVersion, "metrics": result.Metrics}, nil
	}
	fields, err := wireObject(reflection.Get(field).Message().Interface())
	if err != nil {
		return nil, err
	}
	fields["type"] = kind
	return fields, nil
}

type trainingProgress struct {
	running bool
	stage   string
	tenth   int
	last    time.Time
}

var progressPercent = regexp.MustCompile(`([0-9]+)%`)

func (p *trainingProgress) log(op, id string, body, pending map[string]any) {
	if q, ok := pending["queue_snapshot"].(map[string]any); ok {
		if q["running"] == true {
			if !p.running {
				slog.Info("Training operation running", "operation", op, "request_id", id)
			}
			p.running = true
		} else if wait, ok := q["estimated_wait_seconds"]; ok {
			slog.Info("Training operation queued", "operation", op, "request_id", id, "estimated_wait_seconds", wait)
		} else {
			slog.Info("Training operation queued", "operation", op, "request_id", id)
		}
	}
	progress := stringFromAny(pending["progress"])
	waiting := progress == "" && pending["checkpoint_loading"] == true
	if progress == "" && pending["checkpoint_loading"] == true {
		progress = "Waiting for checkpoint: " + stringFromAny(pending["message"])
	}
	if progress == "" {
		return
	}
	stage, _, _ := strings.Cut(progress, ":")
	tenth := -1
	if part := progressPercent.FindStringSubmatch(progress); part != nil {
		percent, _ := strconv.Atoi(part[1])
		tenth = percent / 10
	}
	if p.stage == stage && tenth <= p.tenth && time.Since(p.last) < time.Minute {
		return
	}
	if p.stage != stage {
		p.tenth = -1
	}
	p.stage, p.tenth, p.last = stage, max(tenth, p.tenth), time.Now()
	if path := strings.TrimRight(stringFromAny(body["path"]), "/"); path != "" {
		id = path[strings.LastIndexByte(path, '/')+1:]
	}
	label := ""
	for _, part := range strings.Split(op, "_") {
		if part != "" {
			label += strings.ToUpper(part[:1]) + part[1:]
		}
	}
	if waiting {
		slog.Info(fmt.Sprintf("%s %s is waiting for a checkpoint to load: %s", label, id, stringFromAny(pending["message"])))
		return
	}
	slog.Info(fmt.Sprintf("%s %s is in progress: %s", label, id, progress))
}

func (r *NativeTrainingRuntime) pollFuture(ctx context.Context, body any, idle time.Duration, v2 bool, operation string) (map[string]any, error) {
	h := map[string]string{acceptTraining: "v2"}
	path := "/api/v1/retrieve_future"
	var payload []byte
	var err error
	if v2 {
		path = "/api/v2/retrieve_future"
		msg, routing, parseErr := wireRequest("retrieve_future", body)
		if parseErr != nil {
			return nil, parseErr
		}
		for k, v := range routing {
			h[k] = v
		}
		h["Content-Type"], h["Accept"] = protobufType, protobufType
		payload, err = proto.Marshal(msg)
	} else {
		payload, err = json.Marshal(body)
	}
	if err != nil {
		return nil, err
	}
	return r.readFuture(ctx, path, h, payload, idle, v2, operation)
}
