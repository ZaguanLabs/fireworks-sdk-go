package sdk

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"regexp"
	"slices"
	"strings"

	pb "github.com/ZaguanLabs/fireworks-sdk-go/training/sdk/internal/wire"
	training "github.com/ZaguanLabs/fireworks-sdk-go/training/types"
	"google.golang.org/protobuf/proto"
)

// Custom loss graphs use the same named inputs and operations as the Python SDK.
type CustomLossGraph = training.CustomLossGraph
type CustomLossInput = training.CustomLossInput
type CustomLossNode = training.CustomLossNode

//go:embed custom_loss_ops.json
var customLossRules []byte

type LossHandle struct {
	Name     string
	Inputs   []CustomLossInput
	LossID   string
	runtime  *NativeTrainingRuntime
	service  *FiretitanServiceClient
	fallback CustomTensorLoss
}

// LossRef refers to an earlier node or input in the graph.
func LossRef(name string) map[string]any { return map[string]any{"ref": name} }

// LossOutput builds the final (loss, metrics) node. Values are node names.
func LossOutput(loss string, metrics map[string]string) CustomLossNode {
	values := make(map[string]any, len(metrics))
	for key, name := range metrics {
		values[key] = LossRef(name)
	}
	pair := []any{LossRef(loss), map[string]any{"dict": values}}
	return CustomLossNode{Op: "output", Name: "output", Target: "output", Args: []any{map[string]any{"tuple": pair}}}
}

func validateCustomLoss(name string, inputs []CustomLossInput, g CustomLossGraph) error {
	var rules struct {
		Functions  []string `json:"allowed_functions"`
		Methods    []string `json:"allowed_methods"`
		Attributes []string `json:"allowed_getattr_attrs"`
	}
	if err := json.Unmarshal(customLossRules, &rules); err != nil {
		return err
	}
	if len(name) == 0 || len(name) > 128 || len(inputs) == 0 || len(inputs) > 16 || inputs[0].Name != "logprobs" || inputs[0].Rank == 0 {
		return fmt.Errorf("custom loss needs a name and a rank 1 or 2 logprobs input first")
	}
	if g.Format != nil && *g.Format != 1 || len(g.Nodes) <= len(inputs) || len(g.Nodes) > 512 || g.Nodes[len(g.Nodes)-1].Op != "output" {
		return fmt.Errorf("invalid custom loss graph format, size or output")
	}
	inputName := regexp.MustCompile("^[a-z_][a-z0-9_]{0,63}$")
	metricName := regexp.MustCompile("^custom/[a-z0-9_./-]{1,64}:(sum|mean)$")
	seen := map[string]bool{}
	for i, node := range g.Nodes {
		if node.Name == "" || seen[node.Name] {
			return fmt.Errorf("invalid or duplicate loss node %q", node.Name)
		}
		if i < len(inputs) {
			in := inputs[i]
			if !inputName.MatchString(in.Name) || in.Rank < 0 || in.Rank > 2 || node.Op != "placeholder" || node.Name != in.Name {
				return fmt.Errorf("invalid custom loss input %q", in.Name)
			}
		} else {
			switch node.Op {
			case "call_function":
				if !slices.Contains(rules.Functions, node.Target) {
					return fmt.Errorf("unsupported loss function %q", node.Target)
				}
				if node.Target == "builtins.getattr" && (len(node.Args) != 2 || !slices.Contains(rules.Attributes, fmt.Sprint(node.Args[1]))) {
					return fmt.Errorf("unsupported loss attribute")
				}
			case "call_method":
				if !slices.Contains(rules.Methods, node.Target) {
					return fmt.Errorf("unsupported loss method %q", node.Target)
				}
			case "output":
				if i != len(g.Nodes)-1 || len(node.Args) != 1 {
					return fmt.Errorf("expected a single output pair")
				}
				pair, _ := node.Args[0].([]any)
				if tuple, ok := node.Args[0].(map[string]any); ok {
					pair, _ = tuple["tuple"].([]any)
				}
				if len(pair) != 2 {
					return fmt.Errorf("expected (loss, metrics)")
				}
				loss, _ := pair[0].(map[string]any)
				out, _ := pair[1].(map[string]any)
				metrics, ok := out["dict"].(map[string]any)
				if loss["ref"] == nil || !ok || len(metrics) > 64 {
					return fmt.Errorf("invalid custom loss output")
				}
				for k, v := range metrics {
					ref, _ := v.(map[string]any)
					if !metricName.MatchString(k) || ref["ref"] == nil {
						return fmt.Errorf("invalid loss metric %q", k)
					}
				}
			default:
				return fmt.Errorf("unsupported custom loss operation %q", node.Op)
			}
		}
		if v, ok := node.Kwargs["device"]; ok {
			ref, _ := v.(map[string]any)
			if ref["ref"] == nil {
				return fmt.Errorf("literal device unsupported")
			}
		}
		if err := validateLossRefs(node.Args, seen); err != nil {
			return err
		}
		if err := validateLossRefs(node.Kwargs, seen); err != nil {
			return err
		}
		seen[node.Name] = true
	}
	return nil
}

func validateLossRefs(v any, seen map[string]bool) error {
	switch value := v.(type) {
	case map[string]any:
		if raw, ok := value["ref"]; ok {
			ref, ok := raw.(string)
			if !ok || !seen[ref] {
				return fmt.Errorf("invalid loss node reference %v", raw)
			}
		}
		for _, item := range value {
			if err := validateLossRefs(item, seen); err != nil {
				return err
			}
		}
	case []any:
		for _, item := range value {
			if err := validateLossRefs(item, seen); err != nil {
				return err
			}
		}
	}
	return nil
}

func customLossWire(body any) (proto.Message, map[string]string, error) {
	data, err := json.Marshal(body)
	if err != nil {
		return nil, nil, err
	}
	var req struct {
		training.CreateCustomLossRequest
		SessionID string `json:"session_id"`
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := dec.Decode(&req); err != nil {
		return nil, nil, err
	}
	return encodeCustomLoss(req.SessionID, req.CreateCustomLossRequest)
}

func encodeCustomLoss(session string, req training.CreateCustomLossRequest) (*pb.CreateCustomLossRequest, map[string]string, error) {
	if session == "" {
		return nil, nil, fmt.Errorf("create_custom_loss requires a training session")
	}
	if err := validateCustomLoss(req.Name, req.Inputs, req.Graph); err != nil {
		return nil, nil, err
	}
	msg := &pb.CreateCustomLossRequest{Name: req.Name, CustomLossSeqId: int64(req.CustomLossSeqID), Graph: &pb.CustomLossGraph{Format: 1}}
	for _, in := range req.Inputs {
		msg.Inputs = append(msg.Inputs, &pb.CustomLossInput{Name: in.Name, Rank: int32(in.Rank)})
	}
	for _, node := range req.Graph.Nodes {
		n := &pb.CustomLossNode{Op: node.Op, Target: node.Target, Name: node.Name, Kwargs: map[string]*pb.ConfigValue{}}
		for _, a := range node.Args {
			v, err := wireConfig(a)
			if err != nil {
				return nil, nil, err
			}
			n.Args = append(n.Args, v)
		}
		for key, a := range node.Kwargs {
			v, err := wireConfig(a)
			if err != nil {
				return nil, nil, err
			}
			n.Kwargs[key] = v
		}
		msg.Graph.Nodes = append(msg.Graph.Nodes, n)
	}
	return msg, map[string]string{sessionHeader: session}, nil
}

// CreateCustomLoss binds a graph to the sole active trainer session. With multiple
// sessions, call CreateCustomLoss on the intended training client directly.
func (c *FiretitanServiceClient) CreateCustomLoss(ctx context.Context, name string, inputs []CustomLossInput, graph CustomLossGraph, fallback ...CustomTensorLoss) (*LossHandle, error) {
	c.lifecycleMu.Lock()
	trainers := slices.Clone(c.trainingClients)
	c.lifecycleMu.Unlock()
	if len(trainers) == 0 {
		return nil, fmt.Errorf("create a training client before registering a loss")
	}
	for _, other := range trainers[1:] {
		a, _ := trainers[0].ComputeBackend.(*NativeTrainingRuntime)
		b, _ := other.ComputeBackend.(*NativeTrainingRuntime)
		if a != b {
			return nil, fmt.Errorf("select a training client for this loss")
		}
	}
	return trainers[0].CreateCustomLoss(ctx, name, inputs, graph, fallback...)
}

// CreateCustomLoss registers an explicit tensor graph. The optional Go gradient
// callback runs locally when the trainer does not support graph execution.
func (c *FiretitanTrainingClient) CreateCustomLoss(ctx context.Context, name string, inputs []CustomLossInput, graph CustomLossGraph, fallback ...CustomTensorLoss) (*LossHandle, error) {
	ctx, done, err := c.beginOperation(ctx)
	if err != nil {
		return nil, err
	}
	defer done()
	r, _ := c.ComputeBackend.(*NativeTrainingRuntime)
	h := &LossHandle{Name: name, Inputs: slices.Clone(inputs), runtime: r, service: c.Service}
	if len(fallback) > 1 {
		return nil, fmt.Errorf("expected at most one fallback")
	}
	if len(fallback) == 1 {
		h.fallback = fallback[0]
	}
	session := "local"
	if r != nil {
		session = r.SessionID
	}
	msg, headers, err := encodeCustomLoss(session, training.CreateCustomLossRequest{Inputs: inputs, Graph: graph, Name: name})
	if err != nil {
		return nil, err
	}
	if r != nil && c.usesV2() {
		h.LossID, err = r.registerLoss(ctx, msg, headers)
		if err != nil {
			return nil, err
		}
	}
	if h.LossID == "" && h.fallback == nil {
		return nil, fmt.Errorf("trainer lacks graph support and no local gradient function was supplied")
	}
	return h, nil
}

func (r *NativeTrainingRuntime) registerLoss(ctx context.Context, msg *pb.CreateCustomLossRequest, headers map[string]string) (string, error) {
	r.lossMu.Lock()
	defer r.lossMu.Unlock()
	data, err := proto.MarshalOptions{Deterministic: true}.Marshal(msg)
	if err != nil {
		return "", err
	}
	key := fmt.Sprintf("%x", sha256.Sum256(data))
	if id, ok := r.lossIDs[key]; ok {
		return id, nil
	}
	msg.CustomLossSeqId = r.lossSequence
	r.lossSequence++
	data, err = proto.Marshal(msg)
	if err != nil {
		return "", err
	}
	headers["Accept"] = protobufType
	headers["Content-Type"] = protobufType
	headers[acceptTraining] = "v2"
	resp, err := r.REST.Post(ctx, "/api/v2/create_custom_loss", trainingWireBytes(data), headers)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	status := resp.StatusCode
	if status == 404 || status == 405 || status == 415 {
		body := bytes.TrimSpace(raw)
		if len(body) > 0 && (body[0] == '{' || body[0] == '[') && json.Valid(body) {
			return "", nil
		}
	}
	result, err := decodeProtobuf(resp, raw, "create_custom_loss", "")
	if err != nil {
		if status == 400 && strings.Contains(strings.ToLower(err.Error()), "does not support server-side custom loss graphs") {
			return "", nil
		}
		return "", err
	}
	id := stringFromAny(result["loss_id"])
	if id == "" {
		return "", fmt.Errorf("create_custom_loss returned an empty loss_id")
	}
	if r.lossIDs == nil {
		r.lossIDs = map[string]string{}
	}
	r.lossIDs[key] = id
	return id, nil
}

func (c *FiretitanTrainingClient) ForwardBackwardCustomLoss(ctx context.Context, data []TrainingDatum, h *LossHandle) (ForwardBackwardOutput, error) {
	ctx, done, err := c.beginOperation(ctx)
	if err != nil {
		return ForwardBackwardOutput{}, err
	}
	defer done()
	r, _ := c.ComputeBackend.(*NativeTrainingRuntime)
	if h == nil || h.runtime != r || h.service != c.Service || len(data) == 0 {
		return ForwardBackwardOutput{}, fmt.Errorf("custom loss requires data and a handle from this session")
	}
	for i, d := range data {
		for j, in := range h.Inputs {
			key := in.Name
			if j == 0 {
				key = "target_tokens"
			}
			t, ok := d.LossFnInputs[key]
			rank := len(t.Shape)
			if t.Shape == nil {
				rank = 1
			}
			if !ok || rank != in.Rank {
				return ForwardBackwardOutput{}, fmt.Errorf("datum %d requires %s of rank %d", i, key, in.Rank)
			}
		}
	}
	if h.LossID != "" && c.usesV2() {
		return c.ForwardBackward(ctx, data, "custom", map[string]any{"loss_id": h.LossID})
	}
	return c.forwardBackwardLogprobs(ctx, data, h.fallback)
}

func (c *FiretitanTrainingClient) forwardBackwardLogprobs(ctx context.Context, data []TrainingDatum, loss CustomTensorLoss) (ForwardBackwardOutput, error) {
	var zero ForwardBackwardOutput
	if loss == nil {
		return zero, fmt.Errorf("local custom loss gradient function is required")
	}
	batch := make([]TrainingDatum, len(data))
	targets := make([][]int64, len(data))
	for i, d := range data {
		target, ok := d.LossFnInputs["target_tokens"]
		if !ok {
			return zero, fmt.Errorf("missing target_tokens")
		}
		b, err := json.Marshal(target.Data)
		if err != nil {
			return zero, err
		}
		if err = json.Unmarshal(b, &targets[i]); err != nil {
			return zero, err
		}
		batch[i] = TrainingDatum{ModelInput: d.ModelInput, LossFnInputs: map[string]TensorData{"target_tokens": target, "weights": {Data: make([]float32, len(targets[i])), DType: "float32", Shape: target.Shape}}}
	}
	f, err := c.Forward(ctx, batch, "cross_entropy", nil)
	if err != nil {
		return zero, err
	}
	if len(f.LossFnOutputs) != len(data) {
		return zero, fmt.Errorf("forward output count differs from batch size")
	}
	probs := make([]TensorData, len(data))
	for i, row := range f.LossFnOutputs {
		v, ok := row["logprobs"]
		if !ok {
			return zero, fmt.Errorf("missing logprobs")
		}
		if tensor, ok := v.(TensorData); ok {
			probs[i] = tensor
			continue
		}
		if fields, ok := v.(map[string]any); ok {
			probs[i].Data = fields["data"]
			probs[i].DType = "float32"
			raw, err := json.Marshal(fields["shape"])
			if err != nil {
				return zero, err
			}
			if err = json.Unmarshal(raw, &probs[i].Shape); err != nil {
				return zero, err
			}
			continue
		}
		return zero, fmt.Errorf("invalid logprobs")
	}
	grads, metrics, err := loss(data, probs)
	if err != nil {
		return zero, err
	}
	if len(grads) != len(data) {
		return zero, fmt.Errorf("gradient count differs from batch size")
	}
	for i, g := range grads {
		vals, err := tensorFloat64Slice(g.Data)
		if err != nil {
			return zero, err
		}
		if len(vals) != len(targets[i]) {
			return zero, fmt.Errorf("gradient size differs from target size")
		}
		weights := make([]float32, len(vals))
		for j, x := range vals {
			if targets[i][j] >= 0 {
				weights[j] = -float32(x)
			}
		}
		batch[i].LossFnInputs["weights"] = TensorData{Data: weights, DType: "float32", Shape: batch[i].LossFnInputs["target_tokens"].Shape}
	}
	out, err := c.ForwardBackward(ctx, batch, "cross_entropy", nil)
	if err == nil {
		if out.Metrics == nil {
			out.Metrics = map[string]float64{}
		}
		for k, v := range metrics {
			out.Metrics[k] = v
		}
	}
	return out, err
}

func (c *FiretitanTrainingClient) ForwardBackwardCustomLossFuture(ctx context.Context, data []TrainingDatum, h *LossHandle) *Future[ForwardBackwardOutput] {
	return submitTrainingFuture(c, ctx, func(ctx context.Context) (ForwardBackwardOutput, error) {
		return c.ForwardBackwardCustomLoss(ctx, data, h)
	})
}
