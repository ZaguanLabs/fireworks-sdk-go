package sdk

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"regexp"
	"time"
)

const RolloutTokensFormatHeader = "X-Fireworks-Rollout-Tokens-Format"

var rolloutFileID = regexp.MustCompile("^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

// ValidateRolloutTokensReferences checks a complete trajectory. A zero now skips expiration checks.
func ValidateRolloutTokensReferences(raw any, store string, now time.Time, minTTL time.Duration) (*RoutingReferences, error) {
	return validateRolloutFiles(raw, store, now, minTTL, make(map[[2]string]RoutingFile))
}

func validateRolloutFiles(raw any, store string, now time.Time, minTTL time.Duration, seen map[[2]string]RoutingFile) (*RoutingReferences, error) {
	data, err := json.Marshal(raw)
	if err != nil {
		return nil, err
	}
	var refs RoutingReferences
	if err = json.Unmarshal(data, &refs); err != nil {
		return nil, err
	}
	if err = refs.Validate(); err != nil {
		return nil, err
	}
	if refs.Length < 2 || refs.HasGaps() {
		return nil, fmt.Errorf("rollout references require at least two tokens and no gaps")
	}
	for _, f := range refs.Files {
		domain, _ := f["store_id"].(string)
		id, _ := f["file_id"].(string)
		rows, validRows := intFromStrictAny(f["row_count"])
		expires, validExpiry := intFromStrictAny(f["expires_at"])
		if domain == "" || store != "" && domain != store || !rolloutFileID.MatchString(id) || f["format"] != "parquet_v1" || !validRows || rows <= 0 || !validExpiry || expires <= 0 {
			return nil, fmt.Errorf("invalid rollout file metadata or shared store")
		}
		if !now.IsZero() && !time.Unix(int64(expires), 0).After(now.Add(minTTL)) {
			return nil, fmt.Errorf("rollout file %s expires too soon", id)
		}
		key := [2]string{domain, id}
		if prev, ok := seen[key]; ok && !reflect.DeepEqual(prev, f) {
			return nil, fmt.Errorf("conflicting metadata for rollout file %s", id)
		}
		seen[key] = f
	}
	return &refs, nil
}

type RolloutTokenOptions struct {
	Routing, SamplingMask, SampleExtra *RoutingReferences
}

// ModelInputFromRolloutTokens uses L trajectory tokens for L-1 input positions.
func ModelInputFromRolloutTokens(raw any, opts ...RolloutTokenOptions) (map[string]any, error) {
	refs, err := ValidateRolloutTokensReferences(raw, "", time.Time{}, 0)
	if err != nil {
		return nil, err
	}
	out := map[string]any{"chunks": []map[string]any{}, "rollout_tokens_references": refs}
	if len(opts) > 1 {
		return nil, fmt.Errorf("expected one set of rollout options")
	}
	if len(opts) == 1 {
		opt := opts[0]
		for key, extra := range map[string]*RoutingReferences{"routing_references": opt.Routing, "sampling_mask_references": opt.SamplingMask, "sample_extra_references": opt.SampleExtra} {
			if extra == nil {
				continue
			}
			if err := extra.Validate(); err != nil {
				return nil, err
			}
			if extra.Length != refs.Length-1 {
				return nil, fmt.Errorf("%s must cover L-1 positions", key)
			}
			out[key] = extra
		}
		if opt.Routing != nil {
			out["routing_matrix_format"] = "parquet_v1"
		}
	}
	return out, nil
}

func (c *FiretitanTrainingClient) usesV2() bool {
	if r, ok := c.ComputeBackend.(*NativeTrainingRuntime); ok && r.REST != nil {
		return r.route("forward", c.ModelID).version.Load() == 2
	}
	return c.Comms() == CommsV2
}
func (c *FiretitanTrainingClient) RolloutTokensSupported() bool {
	return c != nil && c.SupportsRolloutTokensReferences && c.R3StoreID != "" && c.usesV2()
}
func (c *FiretitanTrainingClient) validateRollouts(data []TrainingDatum) error {
	seen := make(map[[2]string]RoutingFile)
	for i, d := range data {
		raw := d.ModelInput["rollout_tokens_references"]
		if raw == nil && d.Advantage == nil {
			continue
		}
		if !c.usesV2() || !c.SupportsRolloutTokensReferences {
			return fmt.Errorf("datum %d requires a v2 trainer with rollout token support", i)
		}
		if d.Advantage != nil {
			if _, ok := d.LossFnInputs["advantages"]; ok || math.IsNaN(*d.Advantage) || math.Abs(*d.Advantage) > math.MaxFloat32 {
				return fmt.Errorf("datum %d has invalid or conflicting scalar advantage", i)
			}
		}
		if raw == nil {
			continue
		}
		if c.R3StoreID == "" {
			return fmt.Errorf("rollout tokens require shared storage")
		}
		if chunks := reflect.ValueOf(d.ModelInput["chunks"]); chunks.IsValid() && ((chunks.Kind() != reflect.Slice && chunks.Kind() != reflect.Array) || chunks.Len() != 0) {
			return fmt.Errorf("rollout tokens cannot accompany chunks")
		}
		if _, err := validateRolloutFiles(raw, c.R3StoreID, time.Time{}, 0, seen); err != nil {
			return fmt.Errorf("datum %d: %w", i, err)
		}
	}
	return nil
}

func (c *SampledCompletion) discardRolloutTokens() {
	if c.RolloutTokensReferences != nil {
		c.RolloutTokensReferences = nil
		c.RolloutTokensUnavailableReason = "raw_logprob_fallback"
	}
}

func (c *FiretitanSamplingClient) RolloutTokensSupported() bool {
	return c != nil && c.DeploymentSampler != nil && c.DeploymentSampler.RolloutTokensSupported
}
