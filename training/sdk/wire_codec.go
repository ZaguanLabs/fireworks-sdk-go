package sdk

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"strings"
	"time"

	pb "github.com/ZaguanLabs/fireworks-sdk-go/training/sdk/internal/wire"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
)

// V2UnsupportedError means the operation requires a JSON trainer.
type V2UnsupportedError struct{ Feature string }

func (e *V2UnsupportedError) Error() string { return e.Feature + " is unsupported by Training API v2" }

func wireObject(value any) (map[string]any, error) {
	raw, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	var obj map[string]any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err = dec.Decode(&obj); err != nil {
		return nil, err
	}
	if obj == nil {
		obj = make(map[string]any)
	}
	return obj, nil
}

func decodeWireFields(value any, msg proto.Message) error {
	data, err := json.Marshal(value)
	if err != nil {
		return err
	}
	return protojson.Unmarshal(data, msg)
}

func trainingMessage(operation string) proto.Message {
	switch operation {
	case "create_custom_loss":
		return &pb.CreateCustomLossRequest{}
	case "create_session":
		return &pb.CreateSessionRequest{}
	case "session_heartbeat":
		return &pb.SessionHeartbeatRequest{}
	case "telemetry":
		return &pb.TelemetryRequest{}
	case "create_model":
		return &pb.CreateModelRequest{}
	case "get_server_capabilities", "list_checkpoints":
		return nil
	case "get_info":
		return &pb.GetInfoRequest{}
	case "optim_step":
		return &pb.OptimStepRequest{}
	case "forward", "forward_backward":
		return &pb.TrainingRequest{}
	case "save_weights":
		return &pb.SaveWeightsRequest{}
	case "save_weights_for_sampler":
		return &pb.SaveWeightsForSamplerRequest{}
	case "load_weights":
		return &pb.LoadWeightsRequest{}
	case "load_adapter":
		return &pb.LoadAdapterRequest{}
	case "unload_model":
		return &pb.UnloadModelRequest{}
	case "weight_sync":
		return &pb.WeightSyncRequest{}
	case "retrieve_future":
		return &pb.RetrieveFutureRequest{}
	}
	return nil
}

func wireStrings(values map[string]any) {
	for k, v := range values {
		if v == nil {
			values[k] = ""
		} else if _, ok := v.(string); !ok {
			raw, _ := json.Marshal(v)
			values[k] = string(raw)
		}
	}
}

func wireTelemetry(events []any) error {
	for _, entry := range events {
		e, ok := entry.(map[string]any)
		if !ok {
			return fmt.Errorf("invalid telemetry event")
		}
		kind := strings.ToLower(stringFromAny(e["event"]))
		delete(e, "event")
		severity := "SEVERITY_" + strings.ToUpper(stringFromAny(e["severity"]))
		e["severity"] = pb.Severity_value[severity]
		if stamp, err := time.Parse(time.RFC3339Nano, stringFromAny(e["timestamp"])); err == nil {
			e["timestamp"] = stamp.UTC().Format(time.RFC3339Nano)
		}
		var keys []string
		switch kind {
		case "session_start":
		case "session_end":
			keys = []string{"duration"}
		case "unhandled_exception":
			keys = []string{"error_type", "error_message", "traceback"}
		default:
			kind = "generic"
			keys = []string{"event_name", "event_data"}
			data, _ := e["event_data"].(map[string]any)
			wireStrings(data)
		}
		fields := map[string]any{}
		for _, k := range keys {
			fields[k] = e[k]
			delete(e, k)
		}
		e[kind] = fields
	}
	return nil
}

// Convert the public JSON field names only for control messages. Binary tensors
// are encoded separately so integer IDs never pass through a float64.
func wireRequest(op string, body any) (proto.Message, map[string]string, error) {
	if op == "create_custom_loss" {
		return customLossWire(body)
	}
	msg := trainingMessage(op)
	headers := map[string]string{}
	if msg == nil {
		return nil, headers, nil
	}
	if op == "forward" || op == "forward_backward" {
		m, ok := body.(map[string]any)
		if !ok {
			return nil, nil, fmt.Errorf("expected a training request")
		}
		headers[modelHeader] = stringFromAny(m["model_id"])
		request, err := encodeTrainingData(op, m)
		return request, headers, err
	}
	fields, err := wireObject(body)
	if err != nil {
		return nil, nil, err
	}
	delete(fields, "type")
	for k, h := range map[string]string{"model_id": modelHeader, "session_id": sessionHeader, "request_id": requestHeader} {
		if k == "session_id" && op == "weight_sync" {
			continue
		}
		if id, ok := fields[k].(string); ok && id != "" {
			headers[h] = id
		}
		delete(fields, k)
	}
	switch op {
	case "create_model", "create_session":
		metadata, _ := fields["user_metadata"].(map[string]any)
		wireStrings(metadata)
		if opt, ok := fields["optimizer_config"].(map[string]any); ok {
			fields["optimizer"] = opt["type"]
			delete(fields, "optimizer_config")
		}
		if fields["projection_head_dim"] != nil {
			return nil, nil, &V2UnsupportedError{"projection_head_dim"}
		}
	case "session_heartbeat", "get_info", "unload_model":
		fields = nil
	case "save_weights":
		delete(fields, "overwrite")
	case "load_weights":
		delete(fields, "weights_access_token")
	case "save_weights_for_sampler":
		metadata, _ := fields["metadata"].(map[string]any)
		calibration, _ := metadata["decision_calibration"].(map[string]any)
		metrics, _ := calibration["metrics"].(map[string]any)
		for group, v := range metrics {
			metrics[group] = map[string]any{"values": v}
		}
	case "optim_step":
		if fields["adam_params"] == nil && fields["optimizer_params"] == nil {
			fields["adam_params"] = map[string]any{}
		}
		params, _ := fields["adam_params"].(map[string]any)
		if d, ok := fields["optimizer_params"].(map[string]any); ok {
			if params != nil {
				return nil, nil, fmt.Errorf("ambiguous optimizer parameters")
			}
			delete(d, "type")
			fields["optimizer_params"] = map[string]any{"dimuon": d}
			params = d
		}
		if params == nil {
			return nil, nil, fmt.Errorf("optimizer parameters required")
		}
		emit := params["emit_grad_norm_metrics"]
		if fields["emit_grad_norm_metrics"] != nil {
			emit = fields["emit_grad_norm_metrics"]
		}
		delete(fields, "emit_grad_norm_metrics")
		delete(params, "emit_grad_norm_metrics")
		switch emit.(type) {
		case bool:
			params["emit_grad_norm_metrics_enabled"] = emit
		case string:
			params["emit_grad_norm_metrics_policy"] = emit
		case nil:
		default:
			return nil, nil, fmt.Errorf("invalid emit_grad_norm_metrics")
		}
	case "telemetry":
		events, _ := fields["events"].([]any)
		if err := wireTelemetry(events); err != nil {
			return nil, nil, err
		}
	}
	if fields != nil {
		if err := decodeWireFields(fields, msg); err != nil {
			return nil, nil, fmt.Errorf("encode %s: %w", op, err)
		}
	}
	return msg, headers, nil
}

// Preserve the distinction between integral floats and integers, and map
// non-finite loss parameters to JSON null on both protocols.
func normalizeLossValue(value any) (any, error) {
	if value == nil {
		return nil, nil
	}
	v := reflect.ValueOf(value)
	switch v.Kind() {
	case reflect.Float32, reflect.Float64:
		if math.IsInf(v.Float(), 0) || math.IsNaN(v.Float()) {
			return nil, nil
		}
		return v.Float(), nil
	case reflect.Array, reflect.Slice:
		out := make([]any, v.Len())
		for i := range out {
			item, err := normalizeLossValue(v.Index(i).Interface())
			if err != nil {
				return nil, err
			}
			out[i] = item
		}
		return out, nil
	case reflect.Map:
		if v.Type().Key().Kind() != reflect.String {
			return nil, &V2UnsupportedError{"loss config with non-string keys"}
		}
		out := map[string]any{}
		iter := v.MapRange()
		for iter.Next() {
			item, err := normalizeLossValue(iter.Value().Interface())
			if err != nil {
				return nil, err
			}
			out[iter.Key().String()] = item
		}
		return out, nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return v.Int(), nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		if v.Uint() > math.MaxInt64 {
			return nil, fmt.Errorf("loss parameter %d exceeds int64", v.Uint())
		}
		return int64(v.Uint()), nil
	case reflect.String:
		if n, ok := value.(json.Number); ok {
			return n, nil
		}
		return v.String(), nil
	case reflect.Bool:
		return v.Bool(), nil
	default:
		return nil, &V2UnsupportedError{fmt.Sprintf("loss config value %T", value)}
	}
}

func wireConfig(value any) (*pb.ConfigValue, error) {
	out := &pb.ConfigValue{}
	switch v := value.(type) {
	case nil:
		out.Kind = &pb.ConfigValue_NullValue{}
	case bool:
		out.Kind = &pb.ConfigValue_BoolValue{BoolValue: v}
	case string:
		out.Kind = &pb.ConfigValue_StringValue{StringValue: v}
	case int, int8, int16, int32, int64:
		out.Kind = &pb.ConfigValue_IntValue{IntValue: reflect.ValueOf(v).Int()}
	case float32:
		out.Kind = &pb.ConfigValue_FloatValue{FloatValue: float64(v)}
	case float64:
		out.Kind = &pb.ConfigValue_FloatValue{FloatValue: v}
	case json.Number:
		if strings.ContainsAny(string(v), ".eE") {
			n, err := v.Float64()
			if err != nil {
				return nil, err
			}
			out.Kind = &pb.ConfigValue_FloatValue{FloatValue: n}
		} else {
			n, err := v.Int64()
			if err != nil {
				return nil, err
			}
			out.Kind = &pb.ConfigValue_IntValue{IntValue: n}
		}
	case []any:
		list := &pb.ConfigList{}
		for _, item := range v {
			val, err := wireConfig(item)
			if err != nil {
				return nil, err
			}
			list.Values = append(list.Values, val)
		}
		out.Kind = &pb.ConfigValue_ListValue{ListValue: list}
	case map[string]any:
		m := &pb.ConfigMap{Values: map[string]*pb.ConfigValue{}}
		for k, item := range v {
			val, err := wireConfig(item)
			if err != nil {
				return nil, err
			}
			m.Values[k] = val
		}
		out.Kind = &pb.ConfigValue_MapValue{MapValue: m}
	default:
		return nil, &V2UnsupportedError{"loss function config value"}
	}
	return out, nil
}

func checkTensorShape(shape []int64, size int) error {
	if len(shape) == 0 {
		return nil
	}
	elements := int64(1)
	for _, n := range shape {
		if n < 0 || n > 0 && elements > math.MaxInt64/n {
			return fmt.Errorf("invalid tensor shape %v", shape)
		}
		elements *= n
	}
	if elements != int64(size) {
		return fmt.Errorf("shape %v does not match %d elements", shape, size)
	}
	return nil
}

func encodeTensor(t TensorData) (*pb.Tensor, error) {
	out := &pb.Tensor{IsScalar: t.Shape != nil && len(t.Shape) == 0}
	for _, dim := range t.Shape {
		out.Shape = append(out.Shape, int64(dim))
	}
	switch t.DType {
	case "float32":
		out.Dtype = pb.DType_DTYPE_FLOAT32
		values, ok := t.Data.([]float32)
		if !ok {
			b, err := json.Marshal(t.Data)
			if err != nil {
				return nil, err
			}
			if err = json.Unmarshal(b, &values); err != nil {
				return nil, err
			}
		}
		values, err := expandCSR(t, values)
		if err != nil {
			return nil, err
		}
		if out.IsScalar && len(values) != 1 {
			return nil, fmt.Errorf("scalar tensor requires exactly one value")
		}
		if err := checkTensorShape(out.Shape, len(values)); err != nil {
			return nil, err
		}
		out.Data = make([]byte, 0, len(values)*4)
		for _, v := range values {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("non-finite training input")
			}
			out.Data = binary.LittleEndian.AppendUint32(out.Data, math.Float32bits(v))
		}
	case "int64":
		out.Dtype = pb.DType_DTYPE_INT64
		values, ok := t.Data.([]int64)
		if !ok {
			b, err := json.Marshal(t.Data)
			if err != nil {
				return nil, err
			}
			if err = json.Unmarshal(b, &values); err != nil {
				return nil, err
			}
		}
		values, err := expandCSR(t, values)
		if err != nil {
			return nil, err
		}
		if out.IsScalar && len(values) != 1 {
			return nil, fmt.Errorf("scalar tensor requires exactly one value")
		}
		if err := checkTensorShape(out.Shape, len(values)); err != nil {
			return nil, err
		}
		out.Data = make([]byte, 0, len(values)*8)
		for _, v := range values {
			out.Data = binary.LittleEndian.AppendUint64(out.Data, uint64(v))
		}
	default:
		return nil, fmt.Errorf("unsupported tensor dtype %q", t.DType)
	}
	return out, nil
}

func decodeTensor(t *pb.Tensor) (TensorData, error) {
	var out TensorData
	if t == nil {
		return out, fmt.Errorf("missing tensor")
	}
	for _, dim := range t.Shape {
		out.Shape = append(out.Shape, int(dim))
	}
	size := 0
	switch t.Dtype {
	case pb.DType_DTYPE_FLOAT32:
		size = len(t.Data) / 4
		if len(t.Data)%4 != 0 {
			return out, fmt.Errorf("truncated float32 tensor")
		}
		vals := make([]float32, size)
		for i := range vals {
			vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(t.Data[i*4:]))
		}
		out.DType = "float32"
		out.Data = vals
	case pb.DType_DTYPE_INT64:
		size = len(t.Data) / 8
		if len(t.Data)%8 != 0 {
			return out, fmt.Errorf("truncated int64 tensor")
		}
		vals := make([]int64, size)
		for i := range vals {
			vals[i] = int64(binary.LittleEndian.Uint64(t.Data[i*8:]))
		}
		out.DType = "int64"
		out.Data = vals
	default:
		return out, fmt.Errorf("unknown wire dtype %d", t.Dtype)
	}
	if t.IsScalar {
		if len(t.Shape) != 0 || size != 1 {
			return TensorData{}, fmt.Errorf("invalid scalar tensor")
		}
		out.Shape = []int{}
	}
	return out, checkTensorShape(t.Shape, size)
}

func encodeDatum(d TrainingDatum) (*pb.Datum, error) {
	out := &pb.Datum{LossFnInputs: map[string]*pb.Tensor{}}
	if d.Advantage != nil {
		if _, found := d.LossFnInputs["advantages"]; found {
			return nil, fmt.Errorf("scalar advantage conflicts with per-token advantages")
		}
		v := float32(*d.Advantage)
		if math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
			return nil, fmt.Errorf("advantage must be finite")
		}
		out.Advantage = &v
	}
	if raw := d.ModelInput["rollout_tokens_references"]; raw != nil {
		if _, err := ValidateRolloutTokensReferences(raw, "", time.Time{}, 0); err != nil {
			return nil, err
		}
	}
	for name, tensor := range d.LossFnInputs {
		t, err := encodeTensor(tensor)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		out.LossFnInputs[name] = t
	}
	for _, k := range []string{"top_sampling_references", "routing_matrices"} {
		if d.ModelInput[k] != nil {
			return nil, &V2UnsupportedError{k}
		}
	}
	for key, field := range map[string]**pb.References{"rollout_tokens_references": &out.RolloutTokens, "routing_references": &out.Routing, "sampling_mask_references": &out.SamplingMask, "sample_extra_references": &out.SampleExtra} {
		if ref := d.ModelInput[key]; ref != nil {
			*field = &pb.References{}
			if err := decodeWireFields(ref, *field); err != nil {
				return nil, fmt.Errorf("%s: %w", key, err)
			}
		}
	}
	var chunks []struct {
		Type           string  `json:"type"`
		Tokens         []int32 `json:"tokens"`
		Data           []byte  `json:"data"`
		ExpectedTokens *int64  `json:"expected_tokens"`
	}
	raw, err := json.Marshal(d.ModelInput["chunks"])
	if err != nil {
		return nil, err
	}
	if err = json.Unmarshal(raw, &chunks); err != nil {
		return nil, err
	}
	if len(chunks) > 0 && out.RolloutTokens != nil {
		return nil, fmt.Errorf("rollout references cannot accompany chunks")
	}
	for _, chunk := range chunks {
		c := &pb.Chunk{}
		switch chunk.Type {
		case "encoded_text":
			tokens := make([]byte, 0, 4*len(chunk.Tokens))
			for _, v := range chunk.Tokens {
				tokens = binary.LittleEndian.AppendUint32(tokens, uint32(v))
			}
			c.Kind = &pb.Chunk_Text{Text: &pb.TextChunk{Tokens: tokens}}
		case "image":
			c.Kind = &pb.Chunk_Image{Image: &pb.ImageChunk{Data: chunk.Data, ExpectedTokens: chunk.ExpectedTokens}}
		default:
			return nil, &V2UnsupportedError{"input chunk " + chunk.Type}
		}
		out.Chunks = append(out.Chunks, c)
	}
	return out, nil
}

func encodeTrainingData(op string, body map[string]any) (*pb.TrainingRequest, error) {
	input, ok := body[op+"_input"].(map[string]any)
	if !ok {
		return nil, fmt.Errorf("missing %s_input", op)
	}
	seq, _ := numberAsInt(body["seq_id"])
	req := &pb.TrainingRequest{SeqId: int64(seq), LossFn: fmt.Sprint(input["loss_fn"]), LossFnConfig: map[string]*pb.ConfigValue{}}
	normalized, err := normalizeLossValue(input["loss_fn_config"])
	config, _ := normalized.(map[string]any)
	if err != nil {
		return nil, err
	}
	for k, v := range config {
		val, err := wireConfig(v)
		if err != nil {
			return nil, err
		}
		req.LossFnConfig[k] = val
	}
	data, ok := input["data"].([]TrainingDatum)
	if !ok {
		raw, err := json.Marshal(input["data"])
		if err != nil {
			return nil, err
		}
		if err = json.Unmarshal(raw, &data); err != nil {
			return nil, err
		}
	}
	for i, d := range data {
		datum, err := encodeDatum(d)
		if err != nil {
			return nil, fmt.Errorf("datum %d: %w", i, err)
		}
		req.Data = append(req.Data, datum)
	}
	return req, nil
}

// expandCSR uses the upstream bound and accumulates duplicate column entries.
func expandCSR[T int64 | float32](t TensorData, values []T) ([]T, error) {
	if t.SparseCrowIndices == nil && t.SparseColIndices == nil {
		return values, nil
	}
	bad := &V2UnsupportedError{"invalid or oversized sparse CSR tensor"}
	if len(t.Shape) != 2 || t.SparseCrowIndices == nil || t.SparseColIndices == nil {
		return nil, bad
	}
	rows, cols := t.Shape[0], t.Shape[1]
	crow, col := t.SparseCrowIndices, t.SparseColIndices
	if rows < 0 || cols < 0 || cols != 0 && rows > (64<<20)/cols || len(crow) != rows+1 || len(col) != len(values) || crow[0] != 0 || crow[rows] != len(values) {
		return nil, bad
	}
	for i := 1; i < len(crow); i++ {
		if crow[i] < crow[i-1] {
			return nil, bad
		}
	}
	for _, j := range col {
		if j < 0 || j >= cols {
			return nil, bad
		}
	}
	out := make([]T, rows*cols)
	for i := 0; i < rows; i++ {
		for j := crow[i]; j < crow[i+1]; j++ {
			out[i*cols+col[j]] += values[j]
		}
	}
	return out, nil
}
