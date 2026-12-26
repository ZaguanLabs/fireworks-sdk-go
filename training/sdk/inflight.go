package sdk

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
)

const (
	SamplingKindSnapshot = "snapshot"
	SamplingKindInflight = "inflight"
)

// A runtime can create its own session when the service has no reserved session.
func (c *FiretitanTrainingClient) samplingSessionID() string {
	if r, ok := c.ComputeBackend.(*NativeTrainingRuntime); ok && r != nil {
		r.mu.Lock()
		session := r.SessionID
		r.mu.Unlock()
		if IsServerlessSessionID(session) {
			return session
		}
	}
	return c.Service.TrainingSessionID()
}

func (c *FiretitanTrainingClient) samplingRun(ctx context.Context) (string, string) {
	parts := strings.Split(strings.Trim(c.RunName, "/"), "/")
	if len(parts) == 4 && parts[0] == "accounts" && parts[2] == "trainingRuns" {
		return parts[1], parts[3]
	}
	return c.Service.ResolvedAccountID(ctx), c.RunID()
}

// SaveWeightsAndGetSamplingClient saves a pinned snapshot by default. Inflight
// mode publishes ephemeral base weights and requires a serverless session.
func (c *FiretitanTrainingClient) SaveWeightsAndGetSamplingClient(ctx context.Context, name string, tokenizer DeploymentTokenizer, kind ...string) (*FiretitanSamplingClient, error) {
	mode := SamplingKindSnapshot
	if len(kind) > 0 {
		mode = kind[0]
	}
	if len(kind) > 1 || mode != SamplingKindSnapshot && mode != SamplingKindInflight {
		return nil, fmt.Errorf("expected snapshot or inflight sampling")
	}
	if c == nil || c.WeightSyncer == nil || c.WeightSyncer.PolicyClient == nil {
		return nil, fmt.Errorf("%s", SamplingClientFromTrainerMessage)
	}
	service := c.Service
	serverless := service != nil && strings.HasSuffix(strings.TrimRight(service.ManagedBaseURL, "/"), "/training/v1/serverless")
	if mode == SamplingKindInflight {
		if name != "" {
			return nil, fmt.Errorf("inflight saves use generated names")
		}
		if !serverless {
			return nil, fmt.Errorf("inflight sampling requires serverless training")
		}
	} else if c.SamplerBackend == nil && !serverless {
		return nil, fmt.Errorf("%s", SamplingClientFromTrainerMessage)
	}
	if serverless && (mode == SamplingKindInflight || c.SamplerBackend == nil) && (service.Fireworks == nil || !service.Fireworks.hasCredentials() || strings.HasPrefix(service.Fireworks.APIKey(), "tml-") || c.samplingSessionID() == "") {
		return nil, fmt.Errorf("serverless sampling requires credentials and a training session")
	}
	ctx, done, err := c.beginOperation(ctx)
	if err != nil {
		return nil, err
	}
	defer done()
	if mode == SamplingKindInflight {
		return c.saveInflight(ctx, tokenizer)
	}
	if name == "" {
		suffix, err := GenerateSessionID()
		if err != nil {
			return nil, err
		}
		name = "sampler-" + suffix
	}
	qualified := name
	if bound, ok := c.WeightSyncer.PolicyClient.(*NativeTrainingModel); ok {
		qualified = QualifySnapshotName(bound.SnapshotSessionID, name)
	}
	if !checkpointLabelPattern.MatchString(qualified) {
		return nil, fmt.Errorf("invalid sampler snapshot name")
	}
	opts := SaveWeightsForSamplerOptions{}
	if c.Config.LoraRank == 0 {
		opts.CheckpointType = "base"
	}
	saved, err := c.SaveWeightsForSamplerExt(ctx, name, opts)
	if err != nil {
		return nil, err
	}
	if c.SamplerBackend != nil {
		return c.CreateSamplingClient(ctx, saved.Path, tokenizer, nil)
	}
	return c.serverlessSampler(ctx, saved.Path, tokenizer)
}

func (c *FiretitanTrainingClient) serverlessSampler(ctx context.Context, path string, tokenizer DeploymentTokenizer) (*FiretitanSamplingClient, error) {
	path = strings.Trim(strings.TrimPrefix(path, "tinker://"), "/")
	if path == "" {
		return nil, fmt.Errorf("sampler save returned no checkpoint")
	}
	if _, _, _, explicit := ParseTrainingSessionCheckpointPath(path); !explicit {
		account, _ := c.samplingRun(ctx)
		if account == "" {
			return nil, fmt.Errorf("serverless sampling requires an account")
		}
		path = "accounts/" + account + "/trainingSessions/" + c.samplingSessionID() + "/checkpoints/" + path
	}
	model, err := c.Service.serverlessSamplingModel(ctx, path)
	if err != nil {
		return nil, err
	}
	sampler, err := c.Service.newServerlessSamplingClient(model, tokenizer, nil)
	if err != nil {
		return nil, err
	}
	sampler.DeploymentSampler.NegotiateRoutingMatrixFormat(c.RoutingMatrixFormat, c.R3StoreID)
	sampler.DeploymentSampler.RolloutTokensSupported = c.RolloutTokensSupported()
	return sampler, nil
}

func (c *FiretitanTrainingClient) saveInflight(ctx context.Context, tokenizer DeploymentTokenizer) (*FiretitanSamplingClient, error) {
	// Serialize save and publish so an older snapshot cannot overtake a newer one.
	c.operationMu.Lock()
	defer c.operationMu.Unlock()
	service := c.Service
	account, run := c.samplingRun(ctx)
	session := c.samplingSessionID()
	if account == "" || run == "" {
		return nil, fmt.Errorf("inflight sampling requires a run and account")
	}
	if c.inflightVersion == math.MaxInt64 {
		return nil, fmt.Errorf("inflight weight version exhausted")
	}
	c.inflightVersion++
	suffix, err := GenerateSessionID()
	if err != nil {
		return nil, err
	}
	name := fmt.Sprintf("inflight-%d-%s", c.inflightVersion, suffix)
	var uuid [16]byte
	if _, err = rand.Read(uuid[:]); err != nil {
		return nil, err
	}
	uuid[6] = uuid[6]&15 | 64
	uuid[8] = uuid[8]&63 | 128
	namespace := fmt.Sprintf("%x-%x-%x-%x-%x", uuid[:4], uuid[4:6], uuid[6:8], uuid[8:10], uuid[10:])
	// Ephemeral base weights must not change the next persistent checkpoint type.
	previous := c.WeightSyncer.BaseSaved
	saved, err := c.WeightSyncer.SaveOnlyExt(ctx, name, SaveWeightsForSamplerOptions{CheckpointType: "base"})
	c.WeightSyncer.BaseSaved = previous
	if err != nil {
		return nil, err
	}
	checkpoint := strings.Trim(strings.TrimPrefix(saved.Path, "tinker://"), "/")
	if _, _, inner, ok := ParseTrainingSessionCheckpointPath(checkpoint); ok && inner != "" {
		checkpoint = inner
	}
	if checkpoint == "" {
		return nil, fmt.Errorf("inflight save returned no checkpoint")
	}
	rest := NewTrainingRestClient(service.Fireworks.APIKey(), service.ManagedBaseURL, service.Fireworks.shareCredentials(), WithTrainingAdditionalHeaders(serverlessCallerHeaders(service.AdditionalHeaders)))
	for attempt := 0; ; attempt++ {
		current, err := publishInflight(ctx, rest, session, checkpoint, c.inflightVersion)
		if err != nil {
			return nil, err
		}
		if current == nil {
			break
		}
		if attempt >= 4 || *current == math.MaxInt64 {
			return nil, fmt.Errorf("inflight version conflict at %d", *current)
		}
		c.inflightVersion = max(c.inflightVersion, *current) + 1
	}
	if strings.Count(checkpoint, "/") < 2 {
		checkpoint = account + "/" + run + "/" + checkpoint
	}
	path := "accounts/" + account + "/trainingSessions/" + session + "/checkpoints/" + checkpoint
	sampler, err := c.serverlessSampler(ctx, path, tokenizer)
	if err != nil {
		return nil, err
	}
	version := c.inflightVersion
	s := sampler.DeploymentSampler
	s.CacheNamespace = namespace
	s.MinWeightVersion = &version
	s.Inflight = true
	return sampler, nil
}

func publishInflight(ctx context.Context, rest *TrainingRestClient, session, path string, version int64) (*int64, error) {
	resp, err := rest.Post(ctx, "/api/v1/publish_inflight_weights", map[string]any{"session_id": session, "model_path": path, "weight_version": version}, nil)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode == http.StatusConflict {
		var conflict struct {
			Current *int64 `json:"current_weight_version"`
		}
		if json.Unmarshal(data, &conflict) == nil && conflict.Current != nil {
			return conflict.Current, nil
		}
	}
	if resp.StatusCode >= 400 {
		return nil, &NativeTrainingError{Status: resp.StatusCode, Message: ParseAPIErrorBody(data)}
	}
	return nil, nil
}
