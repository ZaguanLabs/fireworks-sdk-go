package sdk

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const (
	DeploymentReadyDefaultTimeout = 600 * time.Second
	DeploymentReadyPoll           = 15 * time.Second
	DeploymentDeletionTimeout     = 60 * time.Second
	DeploymentDeletionPoll        = 2 * time.Second
	HotloadWaitTimeout            = 400 * time.Second
	HotloadWaitPoll               = 5 * time.Second
	DefaultDeploymentDescription  = "Fireworks training deployment"
	HotloadSourceURLHeader        = "x-fireworks-hot-load-source-url"
	HotloadCMEKResourceHeader     = "x-fireworks-hot-load-cmek-resource"
	HotLoadTransitionTypeAsync    = "ASYNC"
	HotLoadTransitionTypeSync     = "SYNC"
	HotloadRecoverySteps          = "Use the Fireworks training cookbook skill's hotload recovery self-check. Common recoveries are: reattach or recreate a stale deployment; for full-parameter training, retry from a matching base checkpoint or resume from DCP; for LoRA, fix deployment attachment rather than changing checkpoint_type."
)

type DeploymentInfo struct {
	BaseModel              string
	DeploymentID           string
	Name                   string
	State                  string
	HotLoadBucketURL       string
	HotLoadTrainerJob      string
	HotLoadTransitionType  string
	DeploymentShapeVersion string
	InferenceModel         string
}

func DeploymentHotLoadTrainerJob(deployment DeploymentInfo) string {
	return deployment.HotLoadTrainerJob
}

type DeploymentConfig struct {
	AcceptShapelessRisk        bool
	DeploymentID               string
	BaseModel                  string
	Description                string
	DeploymentShape            string
	ExpectedDeploymentShape    string
	Region                     string
	MinReplicaCount            int
	MaxReplicaCount            *int
	AcceleratorType            string
	HotLoadBucketType          *string
	HotLoadTrainerJob          string
	HotLoadTransitionType      string
	EnableHotLoad              *bool
	ForTraining                bool
	SkipShapeValidation        bool
	DraftModel                 string
	DraftTokenCount            *int
	DisableSpeculativeDecoding bool
	ExtraArgs                  []string
	ExtraValues                map[string]string
	Annotations                map[string]string
	Preemptible                bool
}

func NormalizeHotLoadTransitionType(value string) (string, error) {
	normalized := strings.ToUpper(strings.TrimSpace(value))
	if normalized == "" {
		return "", nil
	}
	if normalized != HotLoadTransitionTypeAsync && normalized != HotLoadTransitionTypeSync {
		return "", fmt.Errorf("hot_load_transition_type must be one of [ASYNC SYNC], got %q", value)
	}
	return normalized, nil
}

func ParseHotLoadTransitionType(value string) (string, error) {
	normalized := strings.ToUpper(strings.TrimSpace(value))
	if normalized == "" || normalized == "UNSPECIFIED" || normalized == "HOT_LOAD_TRANSITION_TYPE_UNSPECIFIED" {
		return "", nil
	}
	return NormalizeHotLoadTransitionType(value)
}

func EffectiveHotLoadTransitionType(value string) string {
	normalized, err := ParseHotLoadTransitionType(value)
	if err != nil || normalized == "" {
		return HotLoadTransitionTypeAsync
	}
	return normalized
}

func DeploymentConfigFromTrainingProfile(deploymentID, baseModel string, profile TrainingShapeProfile, opts ...DeploymentConfig) (DeploymentConfig, error) {
	deploymentShape := profile.DeploymentShape()
	if strings.TrimSpace(deploymentShape) == "" {
		return DeploymentConfig{}, fmt.Errorf("training profile does not include a deployment_shape_version")
	}
	config := DeploymentConfig{
		DeploymentID:            deploymentID,
		BaseModel:               baseModel,
		DeploymentShape:         deploymentShape,
		ExpectedDeploymentShape: deploymentShape,
	}
	if len(opts) > 0 {
		opt := opts[0]
		opt.DeploymentID = deploymentID
		opt.BaseModel = baseModel
		opt.DeploymentShape = deploymentShape
		opt.ExpectedDeploymentShape = deploymentShape
		config = opt
	}
	return config, nil
}

func (c DeploymentConfig) hotLoadSettings() (bucket, trainer string) {
	if c.HotLoadBucketType != nil {
		bucket = strings.ToUpper(strings.TrimSpace(*c.HotLoadBucketType))
	}
	return bucket, strings.TrimSpace(c.HotLoadTrainerJob)
}

func (c DeploymentConfig) Validate() error {
	bucket, trainer := c.hotLoadSettings()
	if c.EnableHotLoad != nil && *c.EnableHotLoad != (trainer != "" || bucket != "") {
		return fmt.Errorf("enable_hot_load must agree with the trainer or bucket configuration")
	}
	if trainer != "" && bucket != "" && bucket != "FW_HOSTED" {
		return fmt.Errorf("trainer hot load requires FW_HOSTED or an omitted bucket type")
	}
	if bucket == "FW_HOSTED" && trainer == "" && c.ExtraValues["pooled_checkpoint_scope"] != "true" {
		return fmt.Errorf("FW_HOSTED hot load requires the full trainer resource name")
	}
	if err := validateDraftSpec(c.DraftModel, c.DraftTokenCount, c.DisableSpeculativeDecoding); err != nil {
		return err
	}
	if c.AcceptShapelessRisk && strings.TrimSpace(c.DeploymentShape) != "" {
		return fmt.Errorf("accept_shapeless_risk cannot be combined with deployment_shape")
	}
	if _, err := NormalizeHotLoadTransitionType(c.HotLoadTransitionType); err != nil {
		return err
	}
	expected := strings.TrimSpace(c.ExpectedDeploymentShape)
	if expected == "" {
		return nil
	}
	actual := strings.TrimSpace(c.DeploymentShape)
	if actual == expected {
		return nil
	}
	return fmt.Errorf(
		"deployment_shape does not match the RFT deployment shape resolved from the training profile: expected %q, got %q. Use DeploymentConfigFromTrainingProfile(...) or pass the profile's deployment shape version exactly",
		expected,
		actual,
	)
}

type DeploymentManager struct {
	*TrainingRestClient
	InferenceURL  string
	HotloadAPIURL string

	LastHotloadErrorMessage string
	BootTime                time.Duration
}

type DeploymentManagerOption func(*deploymentManagerConfig)

type deploymentManagerConfig struct {
	restOptions   []TrainingRestClientOption
	inferenceURL  string
	hotloadAPIURL string
}

func WithDeploymentInferenceURL(rawURL string) DeploymentManagerOption {
	return func(c *deploymentManagerConfig) {
		c.inferenceURL = rawURL
	}
}

func WithDeploymentHotloadAPIURL(rawURL string) DeploymentManagerOption {
	return func(c *deploymentManagerConfig) {
		c.hotloadAPIURL = rawURL
	}
}

func WithDeploymentAdditionalHeaders(headers map[string]string) DeploymentManagerOption {
	return func(c *deploymentManagerConfig) {
		c.restOptions = append(c.restOptions, WithTrainingAdditionalHeaders(headers))
	}
}

func WithDeploymentVerifySSL(verify bool) DeploymentManagerOption {
	return func(c *deploymentManagerConfig) {
		c.restOptions = append(c.restOptions, WithTrainingVerifySSL(verify))
	}
}

func WithDeploymentHTTPClient(httpClient *http.Client) DeploymentManagerOption {
	return func(c *deploymentManagerConfig) {
		c.restOptions = append(c.restOptions, WithTrainingHTTPClient(httpClient))
	}
}

func WithDeploymentRetryOptions(opts RequestRetryOptions) DeploymentManagerOption {
	return func(c *deploymentManagerConfig) {
		c.restOptions = append(c.restOptions, WithTrainingRetryOptions(opts))
	}
}

func NewDeploymentManager(apiKey, baseURL string, opts ...DeploymentManagerOption) *DeploymentManager {
	if baseURL == "" {
		baseURL = DefaultFireworksAPIURL
	}
	var cfg deploymentManagerConfig
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	rest := NewTrainingRestClient(apiKey, baseURL, cfg.restOptions...)
	inferenceURL := cfg.inferenceURL
	if inferenceURL == "" {
		inferenceURL = baseURL
	}
	hotloadAPIURL := cfg.hotloadAPIURL
	if hotloadAPIURL == "" {
		hotloadAPIURL = baseURL
	}
	return &DeploymentManager{
		TrainingRestClient: rest,
		InferenceURL:       strings.TrimRight(inferenceURL, "/"),
		HotloadAPIURL:      strings.TrimRight(hotloadAPIURL, "/"),
	}
}

func (m *DeploymentManager) HotloadHeaders(ctx context.Context, deploymentID, baseModel, path string, cmekResource ...string) (http.Header, error) {
	accountID, err := m.AccountID(ctx)
	if err != nil {
		return nil, err
	}
	extra := map[string]string{
		"Authorization":        "Bearer " + m.APIKey(),
		"fireworks-model":      baseModel,
		"fireworks-deployment": "accounts/" + accountID + "/deployments/" + deploymentID,
	}
	if path != "" {
		extra[HotloadSourceURLHeader] = path
	}
	if len(cmekResource) > 0 && cmekResource[0] != "" {
		extra[HotloadCMEKResourceHeader] = cmekResource[0]
	}
	headers := m.Headers(extra)
	if err := m.credentials.apply(ctx, headers); err != nil {
		return nil, err
	}
	return headers, nil
}

func (m *DeploymentManager) GetDeployment(ctx context.Context, deploymentID string) (map[string]any, error) {
	accountID, err := m.AccountID(ctx)
	if err != nil {
		return nil, err
	}
	resp, err := m.Get(ctx, "/v1/accounts/"+accountID+"/deployments/"+deploymentID, nil)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode == http.StatusNotFound {
		return nil, nil
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("get deployment %s: HTTP %d: %s", deploymentID, resp.StatusCode, ParseAPIErrorBody(body))
	}
	if len(body) == 0 {
		return map[string]any{}, nil
	}
	var out map[string]any
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func (m *DeploymentManager) GetDeploymentShapeVersion(ctx context.Context, deploymentShape string) (map[string]any, error) {
	accountID, err := m.AccountID(ctx)
	if err != nil {
		return nil, err
	}
	trimmed := strings.TrimLeft(deploymentShape, "/")
	path := "/v1/" + trimmed
	isVersioned := strings.Contains(trimmed, "/versions/")
	if !isVersioned {
		query := url.Values{}
		query.Set("filter", "latest_validated=true")
		query.Set("pageSize", "1")
		path = path + "/versions?" + query.Encode()
	}
	resp, err := m.Get(ctx, path, nil)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("get deployment shape %s for account %s: HTTP %d: %s", deploymentShape, accountID, resp.StatusCode, ParseAPIErrorBody(body))
	}
	if len(body) == 0 {
		return map[string]any{}, nil
	}
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		return nil, err
	}
	if isVersioned {
		return payload, nil
	}
	versions, _ := payload["deploymentShapeVersions"].([]any)
	if len(versions) == 0 {
		return nil, fmt.Errorf("No latest validated deployment-shape version was returned for %q", deploymentShape)
	}
	v, _ := versions[0].(map[string]any)
	if v == nil {
		return nil, fmt.Errorf("deployment shape version payload was not an object")
	}
	return v, nil
}

func (m *DeploymentManager) GetTrainerRegion(ctx context.Context, trainerJob string) string {
	resp, err := m.Get(ctx, "/v1/"+strings.TrimLeft(trainerJob, "/"), nil)
	if err != nil {
		return ""
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return ""
	}
	var payload map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return ""
	}
	trainingConfig, _ := payload["trainingConfig"].(map[string]any)
	return stringFromAny(trainingConfig["region"])
}

func (m *DeploymentManager) DeleteDeployment(ctx context.Context, deploymentID string, ignoreChecks, hard bool) error {
	accountID, err := m.AccountID(ctx)
	if err != nil {
		return err
	}
	query := url.Values{}
	if ignoreChecks {
		query.Set("ignoreChecks", "true")
	}
	if hard {
		query.Set("hard", "true")
	}
	path := "/v1/accounts/" + accountID + "/deployments/" + deploymentID
	if len(query) > 0 {
		path += "?" + query.Encode()
	}
	resp, err := m.Delete(ctx, path, nil)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("delete deployment %s: HTTP %d: %s", deploymentID, resp.StatusCode, ParseAPIErrorBody(body))
	}
	return nil
}

func (m *DeploymentManager) CreateDeployment(ctx context.Context, config DeploymentConfig) (map[string]any, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	accountID, err := m.AccountID(ctx)
	if err != nil {
		return nil, err
	}
	query := url.Values{}
	query.Set("deploymentId", config.DeploymentID)
	if config.AcceptShapelessRisk {
		query.Set("acceptShapelessRisk", "true")
	}
	if config.SkipShapeValidation {
		query.Set("skipShapeValidation", "true")
	}
	if config.DisableSpeculativeDecoding {
		query.Set("disableSpeculativeDecoding", "true")
	}
	path := "/v1/accounts/" + accountID + "/deployments?" + query.Encode()

	resp, err := m.Post(ctx, path, BuildDeploymentBody(config), nil)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode == http.StatusConflict {
		existing, getErr := m.GetDeployment(ctx, config.DeploymentID)
		if getErr != nil {
			return nil, getErr
		}
		if existing != nil {
			return existing, nil
		}
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		hint := HTTPStatusHints[resp.StatusCode]
		extra := ""
		if resp.StatusCode == http.StatusBadRequest {
			extra = "\n  Verify region, deployment_shape, base_model, and extra_args match the selected deployment flow.\n  For hotload, use one documented scope: PER_TRAINER via hot_load_trainer_job, or PER_DEPLOYMENT via a deployment-owned bucket."
		}
		return nil, fmt.Errorf("%s", FormatSDKError(
			fmt.Sprintf("Deployment creation failed (HTTP %d)", resp.StatusCode),
			ParseAPIErrorBody(body),
			hint+extra,
			SDKErrorFormatOptions{DocsURL: DocsSDK},
		))
	}
	if len(body) == 0 {
		return map[string]any{}, nil
	}
	var out map[string]any
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func BuildDeploymentBody(config DeploymentConfig, resolvedRegion ...string) map[string]any {
	_ = config.Validate()
	region := config.Region
	if len(resolvedRegion) > 0 {
		region = resolvedRegion[0]
	}
	description := config.Description
	if description == "" {
		description = DefaultDeploymentDescription
	}
	maxReplicaCount := config.MaxReplicaCount
	if maxReplicaCount == nil {
		defaultMaxReplicaCount := 1
		maxReplicaCount = &defaultMaxReplicaCount
	}
	acceleratorType := config.AcceleratorType
	if acceleratorType == "" {
		acceleratorType = "NVIDIA_H200_141GB"
	}
	bucket, trainer := config.hotLoadSettings()
	enableHotLoad := bucket != "" || trainer != ""

	body := map[string]any{
		"baseModel":       config.BaseModel,
		"description":     description,
		"minReplicaCount": config.MinReplicaCount,
		"maxReplicaCount": *maxReplicaCount,
		"enableHotLoad":   enableHotLoad,
		"forTraining":     config.ForTraining,
	}
	if config.DraftModel != "" {
		body["draftModel"] = config.DraftModel
	}
	if config.DraftTokenCount != nil && *config.DraftTokenCount > 0 {
		body["draftTokenCount"] = *config.DraftTokenCount
	}
	if region != "" {
		body["placement"] = map[string]any{"region": region}
	}
	if bucket != "" {
		body["hotLoadBucketType"] = bucket
	}
	if trainer != "" {
		body["hotLoadTrainerJob"] = trainer
	}
	if config.HotLoadTransitionType != "" {
		transitionType, _ := NormalizeHotLoadTransitionType(config.HotLoadTransitionType)
		body["hotLoadTransitionType"] = transitionType
	}
	if config.DeploymentShape != "" {
		body["deploymentShape"] = config.DeploymentShape
	} else {
		body["acceleratorType"] = acceleratorType
	}
	if len(config.ExtraArgs) > 0 {
		body["extraArgs"] = flattenExtraArgs(config.ExtraArgs)
	}
	if len(config.ExtraValues) > 0 {
		body["extraValues"] = cloneStringMap(config.ExtraValues)
	}
	if len(config.Annotations) > 0 {
		body["annotations"] = cloneStringMap(config.Annotations)
	}
	if config.Preemptible {
		body["preemptible"] = true
	}
	return body
}

func (m *DeploymentManager) ParseDeploymentInfo(deploymentID string, data map[string]any, stateOverride ...string) DeploymentInfo {
	m.accountMu.Lock()
	accountID := m.accountID
	m.accountMu.Unlock()
	state := stringOrDefault(data["state"], "UNKNOWN")
	if len(stateOverride) > 0 && stateOverride[0] != "" {
		state = stateOverride[0]
	}
	transitionType, _ := ParseHotLoadTransitionType(firstString(data, "hotLoadTransitionType", "hot_load_transition_type"))
	return DeploymentInfo{
		DeploymentID:           deploymentID,
		Name:                   stringFromAny(data["name"]),
		State:                  state,
		HotLoadBucketURL:       stringFromAny(data["hotLoadBucketUrl"]),
		HotLoadTrainerJob:      firstString(data, "hotLoadTrainerJob", "hot_load_trainer_job"),
		HotLoadTransitionType:  transitionType,
		DeploymentShapeVersion: firstString(data, "deploymentShape", "deployment_shape"),
		InferenceModel:         "accounts/" + accountID + "/deployments/" + deploymentID,
		BaseModel:              firstString(data, "baseModel", "base_model"),
	}
}

func (m *DeploymentManager) WaitForDeletion(ctx context.Context, deploymentID string, opts ...DeploymentWaitOptions) error {
	opt := deploymentWaitOptions(DeploymentDeletionTimeout, DeploymentDeletionPoll, opts...)
	start := opt.Now()
	for opt.Now().Sub(start) < opt.Timeout {
		data, err := m.GetDeployment(ctx, deploymentID)
		if err != nil {
			return err
		}
		if data == nil || stringFromAny(data["state"]) == "DELETED" {
			return nil
		}
		opt.Sleep(opt.PollInterval)
	}
	return nil
}

func (m *DeploymentManager) CreateOrGet(ctx context.Context, config DeploymentConfig, forceRecreate bool) (DeploymentInfo, error) {
	existing, err := m.GetDeployment(ctx, config.DeploymentID)
	if err != nil {
		return DeploymentInfo{}, err
	}
	if existing != nil {
		state := stringOrDefault(existing["state"], "UNKNOWN")
		if state == "FAILED" || state == "DELETED" || state == "DELETING" || forceRecreate {
			_ = m.DeleteDeployment(ctx, config.DeploymentID, true, true)
			_ = m.WaitForDeletion(ctx, config.DeploymentID)
		} else {
			return m.ParseDeploymentInfo(config.DeploymentID, existing), nil
		}
	}
	created, err := m.CreateDeployment(ctx, config)
	if err != nil {
		return DeploymentInfo{}, err
	}
	return m.ParseDeploymentInfo(config.DeploymentID, created), nil
}

type DeploymentWaitOptions struct {
	Timeout      time.Duration
	PollInterval time.Duration
	Now          func() time.Time
	Sleep        func(time.Duration)
	Probe        func(context.Context, string) bool
	Get          func(context.Context, string) (map[string]any, error)
}

func (m *DeploymentManager) WaitForReady(ctx context.Context, deploymentID string, opts ...DeploymentWaitOptions) (DeploymentInfo, error) {
	opt := deploymentWaitOptions(DeploymentReadyDefaultTimeout, DeploymentReadyPoll, opts...)
	if opt.Probe == nil {
		opt.Probe = m.ProbeInference
	}
	if opt.Get == nil {
		opt.Get = m.GetDeployment
	}
	accountID, err := m.AccountID(ctx)
	if err != nil {
		return DeploymentInfo{}, err
	}
	model := "accounts/" + accountID + "/deployments/" + deploymentID
	start := opt.Now()
	for opt.Now().Sub(start) < opt.Timeout {
		data, err := opt.Get(ctx, deploymentID)
		if err != nil {
			return DeploymentInfo{}, err
		}
		if data == nil {
			return DeploymentInfo{}, fmt.Errorf("%s", FormatSDKError(
				"Deployment '"+deploymentID+"' not found",
				"The control plane returned no deployment record for this deployment ID.",
				"Verify the deployment ID and account. Create the deployment first if this is a new run.",
				SDKErrorFormatOptions{DocsURL: DocsSDK},
			))
		}
		state := stringOrDefault(data["state"], "UNKNOWN")
		if state == "READY" {
			m.BootTime = opt.Now().Sub(start)
			return m.ParseDeploymentInfo(deploymentID, data), nil
		}
		if state == "FAILED" || state == "DELETED" || state == "DELETING" {
			return DeploymentInfo{}, fmt.Errorf("%s", FormatSDKError(
				"Deployment '"+deploymentID+"' entered bad state: "+state,
				"The control plane reports deployment state "+state+", so readiness polling stopped.",
				"Check deployment events and logs in the Fireworks console: "+ConsoleURL+"\n  Recreate the deployment if the config is wrong or the resource was deleted.",
				SDKErrorFormatOptions{DocsURL: DocsSDK, ShowSupport: true},
			))
		}
		if state == "CREATING" && opt.Probe(ctx, model) {
			m.BootTime = opt.Now().Sub(start)
			return m.ParseDeploymentInfo(deploymentID, data, "READY"), nil
		}
		opt.Sleep(opt.PollInterval)
	}
	return DeploymentInfo{}, fmt.Errorf("%s", FormatSDKError(
		fmt.Sprintf("Deployment '%s' not ready within %.0fs", deploymentID, opt.Timeout.Seconds()),
		"The control-plane state did not reach READY and the token-in warmup probe did not return HTTP 200 before the timeout.",
		fmt.Sprintf("Increase the deployment ready timeout (current: %.0fs) and check deployment status in the Fireworks console: %s", opt.Timeout.Seconds(), ConsoleURL),
		SDKErrorFormatOptions{DocsURL: DocsSDK},
	))
}

func (m *DeploymentManager) GetInfo(ctx context.Context, deploymentID string) (DeploymentInfo, bool, error) {
	data, err := m.GetDeployment(ctx, deploymentID)
	if err != nil {
		return DeploymentInfo{}, false, err
	}
	if data == nil {
		return DeploymentInfo{}, false, nil
	}
	return m.ParseDeploymentInfo(deploymentID, data), true, nil
}

func (m *DeploymentManager) DeleteInfo(ctx context.Context, deploymentID string) error {
	return m.DeleteDeployment(ctx, deploymentID, true, true)
}

func (m *DeploymentManager) ScaleToZero(ctx context.Context, deploymentID string) error {
	return m.UpdateRaw(ctx, deploymentID, map[string]any{"maxReplicaCount": 0, "minReplicaCount": 0}, []string{"max_replica_count", "min_replica_count"})
}

func (m *DeploymentManager) UpdateRaw(ctx context.Context, deploymentID string, body map[string]any, updateMask any) error {
	accountID, err := m.AccountID(ctx)
	if err != nil {
		return err
	}
	mask := updateMaskString(updateMask)
	path := "/v1/accounts/" + accountID + "/deployments/" + deploymentID
	if mask != "" {
		query := url.Values{}
		query.Set("updateMask", mask)
		path += "?" + query.Encode()
	}
	resp, err := m.Patch(ctx, path, body, nil)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	payload, _ := io.ReadAll(resp.Body)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("update deployment %s: HTTP %d: %s", deploymentID, resp.StatusCode, ParseAPIErrorBody(payload))
	}
	return nil
}

func (m *DeploymentManager) Update(ctx context.Context, deploymentID string, body map[string]any, updateMask any) (DeploymentInfo, error) {
	accountID, err := m.AccountID(ctx)
	if err != nil {
		return DeploymentInfo{}, err
	}
	mask := updateMaskString(updateMask)
	path := "/v1/accounts/" + accountID + "/deployments/" + deploymentID
	if mask != "" {
		query := url.Values{}
		query.Set("updateMask", mask)
		path += "?" + query.Encode()
	}
	resp, err := m.Patch(ctx, path, body, nil)
	if err != nil {
		return DeploymentInfo{}, err
	}
	defer resp.Body.Close()
	payload, _ := io.ReadAll(resp.Body)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return DeploymentInfo{}, fmt.Errorf("update deployment %s: HTTP %d: %s", deploymentID, resp.StatusCode, ParseAPIErrorBody(payload))
	}
	var out map[string]any
	if len(payload) > 0 {
		if err := json.Unmarshal(payload, &out); err != nil {
			return DeploymentInfo{}, err
		}
	}
	return m.ParseDeploymentInfo(deploymentID, out), nil
}

type HotloadOptions struct {
	IncrementalSnapshotMetadata map[string]any
	ResetPromptCache            ResetPromptCacheMode
	Timeout                     time.Duration
	Path                        string
	CMEKResource                string
}

func (m *DeploymentManager) Hotload(ctx context.Context, deploymentID, baseModel, snapshotIdentity string, opts ...HotloadOptions) (map[string]any, error) {
	var opt HotloadOptions
	if len(opts) > 0 {
		opt = opts[0]
	}
	timeout := opt.Timeout
	if timeout == 0 {
		timeout = HTTPWriteTimeout
	}
	mode, err := normalizePromptCache(opt.ResetPromptCache)
	if err != nil {
		return nil, err
	}
	headers, err := m.HotloadHeaders(ctx, deploymentID, baseModel, opt.Path, opt.CMEKResource)
	if err != nil {
		return nil, err
	}
	url := m.HotloadAPIURL + "/hot_load/v1/models/hot_load"
	ckptType := "BASE (non-delta)"
	if len(opt.IncrementalSnapshotMetadata) > 0 {
		ckptType = "DELTA"
	}
	detail := ""
	if opt.Path != "" {
		detail = " (source=" + opt.Path + ")"
	}
	log.Printf("Hotloading %s snapshot '%s' to deployment '%s'%s", ckptType, snapshotIdentity, deploymentID, detail)
	payload := map[string]any{"identity": snapshotIdentity, "reset_prompt_cache": mode}
	if len(opt.IncrementalSnapshotMetadata) > 0 {
		payload["incremental_snapshot_metadata"] = cloneAnyMap(opt.IncrementalSnapshotMetadata)
	}
	resp, err := m.gatewayJSON(ctx, http.MethodPost, url, headers, payload, timeout)
	if err != nil {
		return nil, err
	}
	if resp.statusCode < 200 || resp.statusCode >= 300 {
		hint := HTTPStatusHints[resp.statusCode]
		return nil, fmt.Errorf("%s", FormatSDKError(
			fmt.Sprintf("Hotload API error (HTTP %d)", resp.statusCode),
			ParseAPIErrorBody(resp.body),
			hint+"\n  Verify the deployment is hotload-enabled, the base model matches the deployment, and the snapshot identity came from save_weights_for_sampler.",
			SDKErrorFormatOptions{DocsURL: DocsSDK},
		))
	}
	return decodeJSONMapOrEmpty(resp.body)
}

func (m *DeploymentManager) HotloadCheckStatus(ctx context.Context, deploymentID, baseModel string, timeout ...time.Duration) (map[string]any, error) {
	requestTimeout := HTTPReadTimeout
	if len(timeout) > 0 && timeout[0] != 0 {
		requestTimeout = timeout[0]
	}
	headers, err := m.HotloadHeaders(ctx, deploymentID, baseModel, "")
	if err != nil {
		return nil, err
	}
	resp, err := m.gatewayJSON(ctx, http.MethodGet, m.HotloadAPIURL+"/hot_load/v1/models/hot_load", headers, nil, requestTimeout)
	if err != nil {
		return nil, err
	}
	if resp.statusCode < 200 || resp.statusCode >= 300 {
		return nil, fmt.Errorf("hotload status: HTTP %d: %s", resp.statusCode, ParseAPIErrorBody(resp.body))
	}
	return decodeJSONMapOrEmpty(resp.body)
}

type HotloadWaitOptions struct {
	Timeout      time.Duration
	PollInterval time.Duration
	Now          func() time.Time
	Sleep        func(time.Duration)
	CheckStatus  func(context.Context, string, string) (map[string]any, error)
}

func (m *DeploymentManager) WaitForHotload(ctx context.Context, deploymentID, baseModel, expectedIdentity string, opts ...HotloadWaitOptions) (bool, error) {
	opt := hotloadWaitOptions(opts...)
	if opt.CheckStatus == nil {
		opt.CheckStatus = func(ctx context.Context, deploymentID, baseModel string) (map[string]any, error) {
			return m.HotloadCheckStatus(ctx, deploymentID, baseModel)
		}
	}
	start := opt.Now()
	m.LastHotloadErrorMessage = ""
	var lastCurrentIdentity string
	lastStage := "unknown"
	var lastReadiness *bool

	for opt.Now().Sub(start) < opt.Timeout {
		status, err := opt.CheckStatus(ctx, deploymentID, baseModel)
		if err != nil {
			opt.Sleep(opt.PollInterval)
			continue
		}
		replicas, ok := status["replicas"].([]any)
		if !ok {
			keys := make([]string, 0, len(status))
			for key := range status {
				keys = append(keys, key)
			}
			return false, fmt.Errorf("%s", FormatSDKError(
				"Unrecognized hotload status response format",
				fmt.Sprintf("Expected 'replicas' list, got keys: %v", keys),
				"The SDK hotload waiter expects the serving status endpoint to return a replicas list. Check the cookbook skill for the supported SDK/serving path, then retry with matching versions.",
				SDKErrorFormatOptions{DocsURL: DocsSDK, ShowSupport: true},
			))
		}

		var replica map[string]any
		var loadedAdapters []any
		currentIdentity := ""
		stage := "pending"
		readiness := false
		if len(replicas) > 0 {
			replica, _ = replicas[0].(map[string]any)
			if replica == nil {
				replica = map[string]any{}
			}
			currentIdentity = stringFromAny(replica["current_snapshot_identity"])
			loadingState, _ := replica["loading_state"].(map[string]any)
			stage = stringOrDefault(loadingState["stage"], "unknown")
			readiness = truthy(replica["readiness"])
			loadedAdapters, _ = replica["loaded_adapters"].([]any)
		}
		lastCurrentIdentity = currentIdentity
		lastStage = stage
		lastReadiness = &readiness

		if readiness && (currentIdentity == expectedIdentity || loadedAdapterReady(loadedAdapters, expectedIdentity)) {
			return true, nil
		}
		if stage == "error" {
			loadingState, _ := replica["loading_state"].(map[string]any)
			errorTarget := stringFromAny(loadingState["target_snapshot_identity"])
			if errorTarget == expectedIdentity {
				cause := "The deployment status reported an error for the requested snapshot. Expected client snapshot: " + expectedIdentity + "; current deployment snapshot: " + formatSnapshotIdentity(currentIdentity) + "; target snapshot: " + errorTarget + "; stage=error."
				m.LastHotloadErrorMessage = FormatSDKError(
					"Hotload failed for snapshot '"+expectedIdentity+"'",
					cause,
					HotloadRecoverySteps,
					SDKErrorFormatOptions{DocsURL: DocsSDK, ShowSupport: true},
				)
				return false, nil
			}
		}
		opt.Sleep(opt.PollInterval)
	}
	m.LastHotloadErrorMessage = m.formatHotloadTimeoutError(expectedIdentity, opt.Timeout, lastCurrentIdentity, lastStage, lastReadiness)
	return false, nil
}

func (m *DeploymentManager) HotloadAndWait(ctx context.Context, deploymentID, baseModel, snapshotIdentity string, opts ...HotloadAndWaitOptions) (bool, error) {
	var opt HotloadAndWaitOptions
	if len(opts) > 0 {
		opt = opts[0]
	}
	_, err := m.Hotload(ctx, deploymentID, baseModel, snapshotIdentity, HotloadOptions{
		IncrementalSnapshotMetadata: opt.IncrementalSnapshotMetadata,
		ResetPromptCache:            opt.ResetPromptCache,
		Timeout:                     opt.RequestTimeout,
		Path:                        opt.Path,
		CMEKResource:                opt.CMEKResource,
	})
	if err != nil {
		return false, err
	}
	return m.WaitForHotload(ctx, deploymentID, baseModel, snapshotIdentity, opt.Wait)
}

type HotloadAndWaitOptions struct {
	IncrementalSnapshotMetadata map[string]any
	ResetPromptCache            ResetPromptCacheMode
	RequestTimeout              time.Duration
	Path                        string
	CMEKResource                string
	Wait                        HotloadWaitOptions
}

type ReattachTrainerOptions struct {
	GetInfo               func(context.Context, string) (DeploymentInfo, bool, error)
	Timeout               time.Duration
	PollInterval          time.Duration
	Now                   func() time.Time
	Sleep                 func(time.Duration)
	ReadReplicaIdentity   func(context.Context, string, string) (string, error)
	Update                func(context.Context, string, map[string]any, any) (DeploymentInfo, error)
	HotLoadTransitionType string
	updateTrainer         bool
	updateTransition      bool
	reconcileExplicit     bool
}

func (m *DeploymentManager) ReattachTrainer(ctx context.Context, deployment DeploymentInfo, baseModel, trainerJobName string, opts ...ReattachTrainerOptions) (DeploymentInfo, error) {
	return m.reattachTrainer(ctx, deployment.DeploymentID, baseModel, trainerJobName, opts...)
}
func (m *DeploymentManager) ReattachTrainerByID(ctx context.Context, deploymentID, baseModel, trainerJobName string, opts ...ReattachTrainerOptions) (DeploymentInfo, error) {
	return m.reattachTrainer(ctx, deploymentID, baseModel, trainerJobName, opts...)
}
func (m *DeploymentManager) reattachTrainer(ctx context.Context, deploymentID, baseModel, trainerJobName string, opts ...ReattachTrainerOptions) (DeploymentInfo, error) {
	opt := reattachTrainerOptions(opts...)
	get := opt.GetInfo
	if get == nil {
		get = m.GetInfo
	}
	update := opt.Update
	if update == nil {
		update = m.Update
	}
	transition, err := NormalizeHotLoadTransitionType(opt.HotLoadTransitionType)
	if err != nil {
		return DeploymentInfo{}, err
	}
	read := func() (DeploymentInfo, error) {
		if err := ctx.Err(); err != nil {
			return DeploymentInfo{}, err
		}
		info, exists, err := get(ctx, deploymentID)
		if err != nil {
			return info, err
		}
		if !exists {
			return info, fmt.Errorf("deployment %q no longer exists", deploymentID)
		}
		if DeploymentTerminalStates[info.State] {
			return info, fmt.Errorf("deployment %q entered bad state %q during trainer re-attach", deploymentID, info.State)
		}
		return info, nil
	}
	deadline := opt.Now().Add(maxDuration(opt.Timeout, time.Second))
	var current DeploymentInfo
	for {
		current, err = read()
		if err != nil {
			return DeploymentInfo{}, err
		}
		if current.State == DeploymentStateReady {
			break
		}
		if !opt.Now().Before(deadline) {
			return DeploymentInfo{}, fmt.Errorf("deployment %q did not reach READY before trainer re-attach", deploymentID)
		}
		opt.Sleep(opt.PollInterval)
	}
	body := map[string]any{}
	mask := []string{}
	if DeploymentHotLoadTrainerJob(current) != trainerJobName {
		body["hotLoadTrainerJob"] = trainerJobName
		mask = append(mask, "hot_load_trainer_job")
	}
	if transition != "" && EffectiveHotLoadTransitionType(current.HotLoadTransitionType) != transition {
		body["hotLoadTransitionType"] = transition
		mask = append(mask, "hot_load_transition_type")
	}
	if len(mask) == 0 {
		return current, nil
	}
	if _, err = update(ctx, deploymentID, body, mask); err != nil {
		return DeploymentInfo{}, err
	}
	deadline = opt.Now().Add(maxDuration(opt.Timeout, time.Second))
	for opt.Now().Before(deadline) {
		current, err = read()
		if err != nil {
			return DeploymentInfo{}, err
		}
		if current.State == DeploymentStateReady && DeploymentHotLoadTrainerJob(current) == trainerJobName && (transition == "" || EffectiveHotLoadTransitionType(current.HotLoadTransitionType) == transition) {
			return current, nil
		}
		opt.Sleep(opt.PollInterval)
	}
	return DeploymentInfo{}, fmt.Errorf("trainer re-attach for deployment %q did not settle in READY", deploymentID)
}

func (m *DeploymentManager) ReadReplicaIdentity(ctx context.Context, deploymentID, baseModel string) (string, error) {
	status, err := m.HotloadCheckStatus(ctx, deploymentID, baseModel)
	if err != nil {
		return "", err
	}
	replicas, _ := status["replicas"].([]any)
	if len(replicas) == 0 {
		return "", nil
	}
	replica, _ := replicas[0].(map[string]any)
	if replica == nil {
		return "", nil
	}
	if identity := stringFromAny(replica["identity"]); identity != "" {
		return identity, nil
	}
	return stringFromAny(replica["current_snapshot_identity"]), nil
}

type WarmupOptions struct {
	MaxRetries    int
	RetryInterval time.Duration
	Sleep         func(time.Duration)
}

func (m *DeploymentManager) Warmup(ctx context.Context, model string, opts ...WarmupOptions) bool {
	opt := WarmupOptions{
		MaxRetries:    30,
		RetryInterval: 10 * time.Second,
		Sleep:         time.Sleep,
	}
	if len(opts) > 0 {
		provided := opts[0]
		if provided.MaxRetries != 0 {
			opt.MaxRetries = provided.MaxRetries
		}
		if provided.RetryInterval != 0 {
			opt.RetryInterval = provided.RetryInterval
		}
		if provided.Sleep != nil {
			opt.Sleep = provided.Sleep
		}
	}
	for attempt := 0; attempt < opt.MaxRetries; attempt++ {
		if m.ProbeInference(ctx, model) {
			return true
		}
		opt.Sleep(opt.RetryInterval)
	}
	return false
}

func (m *DeploymentManager) ProbeInference(ctx context.Context, model string) bool {
	payload := map[string]any{
		"model":       model,
		"prompt":      []int{1, 2},
		"max_tokens":  4,
		"temperature": 0.0,
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return false
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.InferenceURL+"/inference/v1/completions", bytes.NewReader(data))
	if err != nil {
		return false
	}
	req.Header = m.Headers(map[string]string{"Authorization": "Bearer " + m.APIKey()})
	resp, err := m.credentials.do(m.httpClient, req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

func deploymentWaitOptions(defaultTimeout, defaultPoll time.Duration, opts ...DeploymentWaitOptions) DeploymentWaitOptions {
	opt := DeploymentWaitOptions{
		Timeout:      defaultTimeout,
		PollInterval: defaultPoll,
		Now:          time.Now,
		Sleep:        time.Sleep,
	}
	if len(opts) > 0 {
		provided := opts[0]
		if provided.Timeout != 0 {
			opt.Timeout = provided.Timeout
		}
		if provided.PollInterval != 0 {
			opt.PollInterval = provided.PollInterval
		}
		if provided.Now != nil {
			opt.Now = provided.Now
		}
		if provided.Sleep != nil {
			opt.Sleep = provided.Sleep
		}
		if provided.Probe != nil {
			opt.Probe = provided.Probe
		}
		if provided.Get != nil {
			opt.Get = provided.Get
		}
	}
	return opt
}

func firstString(data map[string]any, keys ...string) string {
	for _, key := range keys {
		if value := stringFromAny(data[key]); value != "" {
			return value
		}
	}
	return ""
}

func stringOrDefault(value any, fallback string) string {
	if got := stringFromAny(value); got != "" {
		return got
	}
	return fallback
}

func updateMaskString(updateMask any) string {
	switch value := updateMask.(type) {
	case string:
		return value
	case []string:
		return strings.Join(value, ",")
	default:
		return ""
	}
}

type gatewayJSONResponse struct {
	statusCode int
	body       []byte
}

func (m *DeploymentManager) gatewayJSON(ctx context.Context, method, rawURL string, headers http.Header, body any, timeout time.Duration) (gatewayJSONResponse, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	var reader io.Reader
	if body != nil {
		payload, err := json.Marshal(body)
		if err != nil {
			return gatewayJSONResponse{}, err
		}
		reader = bytes.NewReader(payload)
	}
	req, err := http.NewRequestWithContext(ctx, method, rawURL, reader)
	if err != nil {
		return gatewayJSONResponse{}, err
	}
	req.Header = headers.Clone()
	if body != nil && req.Header.Get("Content-Type") == "" {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := m.credentials.do(m.httpClient, req)
	if err != nil {
		return gatewayJSONResponse{}, err
	}
	defer resp.Body.Close()
	payload, _ := io.ReadAll(resp.Body)
	return gatewayJSONResponse{statusCode: resp.StatusCode, body: payload}, nil
}

func decodeJSONMapOrEmpty(body []byte) (map[string]any, error) {
	if len(body) == 0 {
		return map[string]any{}, nil
	}
	var out map[string]any
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func hotloadWaitOptions(opts ...HotloadWaitOptions) HotloadWaitOptions {
	opt := HotloadWaitOptions{
		Timeout:      HotloadWaitTimeout,
		PollInterval: HotloadWaitPoll,
		Now:          time.Now,
		Sleep:        time.Sleep,
	}
	if len(opts) > 0 {
		provided := opts[0]
		if provided.Timeout != 0 {
			opt.Timeout = provided.Timeout
		}
		if provided.PollInterval != 0 {
			opt.PollInterval = provided.PollInterval
		}
		if provided.Now != nil {
			opt.Now = provided.Now
		}
		if provided.Sleep != nil {
			opt.Sleep = provided.Sleep
		}
		if provided.CheckStatus != nil {
			opt.CheckStatus = provided.CheckStatus
		}
	}
	return opt
}

func loadedAdapterReady(adapters []any, expectedIdentity string) bool {
	for _, adapter := range adapters {
		row, _ := adapter.(map[string]any)
		if row == nil {
			continue
		}
		if stringFromAny(row["identity"]) == expectedIdentity && stringFromAny(row["status"]) == "loaded" {
			return true
		}
	}
	return false
}

func (m *DeploymentManager) formatHotloadTimeoutError(expectedIdentity string, timeout time.Duration, currentIdentity, stage string, readiness *bool) string {
	snapshotState := "Expected client snapshot: " + expectedIdentity + "; current deployment snapshot: " + formatSnapshotIdentity(currentIdentity) + "."
	var cause string
	if currentIdentity != "" && currentIdentity != expectedIdentity {
		cause = "The deployment status did not report the requested snapshot as loaded before the timeout. " + snapshotState
	} else {
		cause = "The deployment status did not become ready for the requested snapshot before the timeout. " + snapshotState
	}
	if stage != "unknown" || readiness != nil {
		ready := "unknown"
		if readiness != nil {
			ready = fmt.Sprintf("%t", *readiness)
		}
		cause += " Last hotload state: stage=" + stage + ", ready=" + ready + "."
	}
	return FormatSDKError(
		fmt.Sprintf("Hotload did not complete within %.0fs", timeout.Seconds()),
		cause,
		fmt.Sprintf("%s\n  If the deployment is simply slow or unhealthy, increase the hotload timeout (current: %.0fs) and check deployment health in the Fireworks console: %s", HotloadRecoverySteps, timeout.Seconds(), ConsoleURL),
		SDKErrorFormatOptions{DocsURL: DocsSDK},
	)
}

func formatSnapshotIdentity(identity string) string {
	if identity == "" {
		return "none"
	}
	return identity
}

func reattachTrainerOptions(opts ...ReattachTrainerOptions) ReattachTrainerOptions {
	opt := ReattachTrainerOptions{
		Timeout:      ReattachSettleTimeout,
		PollInterval: HotloadWaitPoll,
		Now:          time.Now,
		Sleep:        time.Sleep,
	}
	if len(opts) > 0 {
		provided := opts[0]
		opt.GetInfo = provided.GetInfo
		if provided.Timeout != 0 {
			opt.Timeout = provided.Timeout
		}
		if provided.PollInterval != 0 {
			opt.PollInterval = provided.PollInterval
		}
		if provided.Now != nil {
			opt.Now = provided.Now
		}
		if provided.Sleep != nil {
			opt.Sleep = provided.Sleep
		}
		if provided.ReadReplicaIdentity != nil {
			opt.ReadReplicaIdentity = provided.ReadReplicaIdentity
		}
		if provided.Update != nil {
			opt.Update = provided.Update
		}
		opt.HotLoadTransitionType = provided.HotLoadTransitionType
		opt.updateTrainer = provided.updateTrainer
		opt.updateTransition = provided.updateTransition
		opt.reconcileExplicit = provided.reconcileExplicit
	}
	return opt
}

func maxDuration(a, b time.Duration) time.Duration {
	if a > b {
		return a
	}
	return b
}

type ResetPromptCacheMode string

const (
	ResetPromptCacheAll        ResetPromptCacheMode = "all"
	ResetPromptCacheNewSession ResetPromptCacheMode = "new_session"
	ResetPromptCacheNone       ResetPromptCacheMode = "none"
)

func normalizePromptCache(value ResetPromptCacheMode) (ResetPromptCacheMode, error) {
	switch value {
	case "":
		return ResetPromptCacheNewSession, nil
	case ResetPromptCacheAll, ResetPromptCacheNewSession, ResetPromptCacheNone:
		return value, nil
	default:
		return "", fmt.Errorf("invalid reset_prompt_cache mode %q", value)
	}
}
func validateDraftSpec(model string, count *int, disabled bool) error {
	n := 0
	if count != nil {
		n = *count
	}
	if n < 0 || model != "" && n == 0 || disabled && (model != "" || n != 0) {
		return fmt.Errorf("invalid speculative decoding configuration (draft_model=%q, draft_token_count=%d, disabled=%t)", model, n, disabled)
	}
	return nil
}
