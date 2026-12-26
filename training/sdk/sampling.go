package sdk

import (
	"bytes"
	"context"
	cryptorand "crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"math/rand"
	"net"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

type ServerMetrics struct {
	ClientRequestStartedAt  time.Time `json:"-"`
	ClientLatency           *float64  `json:"client_latency,omitempty"`
	CompletionTokens        *int      `json:"completion_tokens,omitempty"`
	Error                   string    `json:"error,omitempty"`
	NumConcurrentRequests   *int      `json:"num_concurrent_requests,omitempty"`
	PrefillQueueDuration    *float64  `json:"prefill_queue_duration,omitempty"`
	GenerationQueueDuration *float64  `json:"generation_queue_duration,omitempty"`
	ServerTTFT              *float64  `json:"server_ttft,omitempty"`
	CachedPromptTokens      *int      `json:"cached_prompt_tokens,omitempty"`
	PromptTokens            *int      `json:"prompt_tokens,omitempty"`
	ServerProcessingTime    *float64  `json:"server_processing_time,omitempty"`
	TokenizerQueueDuration  *float64  `json:"tokenizer_queue_duration,omitempty"`
	TokenizerDuration       *float64  `json:"tokenizer_duration,omitempty"`
	PrefillDuration         *float64  `json:"prefill_duration,omitempty"`
	GenerationDuration      *float64  `json:"generation_duration,omitempty"`
	ClientTTFT              *float64  `json:"client_ttft,omitempty"`
	HTTPStatusCode          *int      `json:"http_status_code,omitempty"`
	TransportError          bool      `json:"transport_error"`
	RetryAttempt            *int      `json:"retry_attempt,omitempty"`
	ResponseRequestID       string    `json:"response_request_id,omitempty"`
	BackendHost             string    `json:"backend_host,omitempty"`
	Deployment              string    `json:"deployment,omitempty"`
	PodTemplateHash         string    `json:"pod_template_hash,omitempty"`
}

type SampledCompletion struct {
	RolloutTokensReferences        *RoutingReferences `json:"rollout_tokens_references,omitempty"`
	RolloutTokensUnavailableReason string             `json:"rollout_tokens_unavailable_reason,omitempty"`
	SampleExtraReferences          *RoutingReferences
	SamplingMaskReferences         *RoutingReferences

	TopSamplingReferences    *RoutingReferences
	RoutingReferences        *RoutingReferences
	EchoedPromptLogprobCount int
	InferenceTopKTokenIDs    [][]int
	InferenceTopKLogprobs    [][]float64
	Text                     string
	FullTokens               []int
	PromptLen                int
	FinishReason             string
	CompletionLen            int
	InferenceLogprobs        []float64
	SamplingLogprobs         []*float64
	LogprobsEchoed           bool
	RoutingMatrices          []string
}

type SampledServerAttempt struct {
	Index              int            `json:"index"`
	Outcome            string         `json:"outcome"`
	StatusCode         *int           `json:"status_code,omitempty"`
	ErrorKind          string         `json:"error_kind,omitempty"`
	ResponseRequestID  string         `json:"response_request_id,omitempty"`
	UpstreamResponseID string         `json:"upstream_response_id,omitempty"`
	ServerMetrics      *ServerMetrics `json:"server_metrics,omitempty"`
}

type SampledRequestResult struct {
	Completions        []SampledCompletion
	ServerMetrics      *ServerMetrics
	LogicalRequestID   string
	Attempts           int
	WallSeconds        float64
	UpstreamResponseID string
	ServerAttempts     []SampledServerAttempt
}

type SamplingRequestError struct {
	WireStatus           *int
	UpstreamResponseID   string
	UpstreamErrorCode    string
	UpstreamErrorType    string
	UpstreamFinishReason string
	RetryBudgetExhausted *bool

	Message          string
	LogicalRequestID string
	Model            string
	Attempts         int
	FinalStatus      int
	FinalErrorKind   string
	RequestID        string
	Context          map[string]any
	ServerAttempts   []SampledServerAttempt
	SourceError      any
	Err              error
}

func (e *SamplingRequestError) Error() string {
	if e.Message != "" {
		return e.Message
	}
	parts := []string{fmt.Sprintf("Sampling request failed after %d attempts:", e.Attempts)}
	if e.FinalStatus != 0 {
		parts = append(parts, fmt.Sprintf("HTTP %d", e.FinalStatus))
	} else if e.FinalErrorKind != "" {
		parts = append(parts, e.FinalErrorKind)
	}
	if e.Model != "" {
		parts = append(parts, "model="+e.Model)
	}
	if e.RequestID != "" {
		parts = append(parts, "request_id="+e.RequestID)
	}
	for _, key := range samplingContextKeys {
		if value, ok := e.Context[key]; ok {
			parts = append(parts, fmt.Sprintf("%s=%v", key, value))
		}
	}
	if e.LogicalRequestID != "" {
		parts = append(parts, "logical_request_id="+e.LogicalRequestID)
	}
	return strings.Join(parts, " ")
}

func (e *SamplingRequestError) Unwrap() error {
	return e.Err
}

func (e *SamplingRequestError) AsErrorRecord() map[string]any {
	record := map[string]any{
		"logical_request_id": e.LogicalRequestID,
		"model":              e.Model,
		"attempts":           e.Attempts,
		"final_status":       e.FinalStatus,
		"final_error_kind":   e.FinalErrorKind,
		"request_id":         e.RequestID,
	}
	if len(e.Context) > 0 {
		record["context"] = cloneAnyMap(e.Context)
	}
	if len(e.ServerAttempts) > 0 {
		record["server_attempts"] = append([]SampledServerAttempt(nil), e.ServerAttempts...)
	}
	for key, value := range map[string]any{"wire_status": e.WireStatus, "upstream_response_id": e.UpstreamResponseID, "upstream_error_code": e.UpstreamErrorCode, "upstream_error_type": e.UpstreamErrorType, "upstream_finish_reason": e.UpstreamFinishReason, "retry_budget_exhausted": e.RetryBudgetExhausted} {
		switch v := value.(type) {
		case string:
			if v != "" {
				record[key] = v
			}
		case *int:
			if v != nil {
				record[key] = *v
			}
		case *bool:
			if v != nil {
				record[key] = *v
			}
		}
	}
	if e.SourceError != nil {
		record["source_error"] = e.SourceError
	}
	return record
}

type DeploymentSamplerTimeoutError struct {
	SamplingRequestError
}

func (e *DeploymentSamplerTimeoutError) As(target any) bool {
	if value, ok := target.(**SamplingRequestError); ok {
		*value = &e.SamplingRequestError
		return true
	}
	return false
}

type FiretitanSampledSequence struct {
	RolloutTokensReferences        *RoutingReferences `json:"rollout_tokens_references,omitempty"`
	RolloutTokensUnavailableReason string             `json:"rollout_tokens_unavailable_reason,omitempty"`
	SampleExtraReferences          *RoutingReferences `json:"sample_extra_references,omitempty"`
	SamplingMaskReferences         *RoutingReferences `json:"sampling_mask_references,omitempty"`

	TopSamplingReferences *RoutingReferences `json:"top_sampling_references,omitempty"`
	RoutingReferences     *RoutingReferences `json:"-"`
	StopReason            string             `json:"stop_reason"`
	Tokens                []int              `json:"_tokens_list"`
	Logprobs              []float64          `json:"_logprobs_list"`
	RoutingMatrices       []string           `json:"routing_matrices,omitempty"`
}

type FiretitanSampleResponse struct {
	Sequences      []FiretitanSampledSequence `json:"sequences"`
	PromptLogprobs []*float64                 `json:"_prompt_logprobs_list"`
}

type FiretitanSamplingParams struct {
	IncludeRolloutTokens bool
	SamplingMask         any
	SampleExtraTokens    *int

	TopSamplingLogprobs  *int
	R3TTLSeconds         *int
	MaxTokens            *int
	Stop                 any
	Temperature          *float64
	TopP                 *float64
	TopK                 *int
	Seed                 *int
	IncludeRoutingMatrix bool
}

type FiretitanSampleOptions struct {
	IncludePromptLogprobs bool
	TopKPromptLogprobs    int
}

type DeploymentTokenizer interface {
	ApplyChatTemplate(messages []map[string]string) ([]int, error)
	Decode(tokenIDs []int) (string, error)
}

type SamplingConcurrencyController interface {
	Acquire(context.Context) error
	Release(*ServerMetrics)
	WindowSize() int
	StepCompleted() map[string]float64
}

// BackendManagedConcurrency selects the deployment's own scheduler in sampler factories.
type BackendManagedConcurrency struct{}

func (BackendManagedConcurrency) Acquire(context.Context) error     { return nil }
func (BackendManagedConcurrency) Release(*ServerMetrics)            {}
func (BackendManagedConcurrency) WindowSize() int                   { return 0 }
func (BackendManagedConcurrency) StepCompleted() map[string]float64 { return nil }

type CompletionRequestOptions struct {
	IncludeRolloutTokens bool
	R3TTLSeconds         *int
	MaxTokens            int
	Temperature          float64
	RawOutput            bool
	Logprobs             bool
	Echo                 bool
	IncludeRoutingMatrix bool
	Stop                 []string
	Extra                map[string]any
	LogicalRequestID     string
	PromptCacheKey       string
	AdditionalHeaders    map[string]string
}

type CompletionRequester func(context.Context, []int, CompletionRequestOptions) (map[string]any, ServerMetrics, error)

type DeploymentSampler struct {
	freeTierNotice         *rateLimitNotice
	CacheNamespace         string
	MinWeightVersion       *int64
	Inflight               bool
	RolloutTokensSupported bool
	credentials            *trainingCredentials
	r3Mu                   sync.Mutex
	routingMatrixFormat    RoutingMatrixFormat
	r3StoreID              string

	r3BindingRequired bool
	InferenceURL      string
	Model             string
	APIKey            string
	Tokenizer         DeploymentTokenizer

	ConcurrencyController     SamplingConcurrencyController
	CompletionRequester       CompletionRequester
	HTTPClient                *http.Client
	Now                       func() time.Time
	Sleep                     func(time.Duration)
	RetryJitter               func() float64
	AdditionalHeaders         map[string]string
	RequestContext            map[string]any
	backendManagedConcurrency bool

	mu                           sync.Mutex
	recentMetrics                []ServerMetrics
	recentMetricsNext            int
	diagnosticMetrics            []timedServerMetrics
	warnedMissingSamplingLogprob bool
}

type DeploymentSamplerOption func(*DeploymentSampler)

func WithDeploymentSamplerTokenizer(tokenizer DeploymentTokenizer) DeploymentSamplerOption {
	return func(s *DeploymentSampler) {
		s.Tokenizer = tokenizer
	}
}

func WithDeploymentSamplerConcurrencyController(controller SamplingConcurrencyController) DeploymentSamplerOption {
	return func(s *DeploymentSampler) {
		switch controller.(type) {
		case BackendManagedConcurrency, *BackendManagedConcurrency:
			s.backendManagedConcurrency = true
			s.ConcurrencyController = nil
		default:
			s.ConcurrencyController = controller
		}
	}
}

// WithBackendManagedConcurrency delegates request concurrency to the serving backend.
func WithBackendManagedConcurrency() DeploymentSamplerOption {
	return func(s *DeploymentSampler) { s.backendManagedConcurrency = true }
}

func WithDeploymentSamplerRequester(requester CompletionRequester) DeploymentSamplerOption {
	return func(s *DeploymentSampler) {
		s.CompletionRequester = requester
	}
}

func WithDeploymentSamplerHTTPClient(client *http.Client) DeploymentSamplerOption {
	return func(s *DeploymentSampler) {
		s.HTTPClient = client
	}
}

func WithDeploymentSamplerClock(now func() time.Time, sleep func(time.Duration)) DeploymentSamplerOption {
	return func(s *DeploymentSampler) {
		if now != nil {
			s.Now = now
		}
		if sleep != nil {
			s.Sleep = sleep
		}
	}
}

func WithDeploymentSamplerRetryJitter(jitter func() float64) DeploymentSamplerOption {
	return func(s *DeploymentSampler) {
		if jitter != nil {
			s.RetryJitter = jitter
		}
	}
}

func WithDeploymentSamplerAdditionalHeaders(headers map[string]string) DeploymentSamplerOption {
	return func(s *DeploymentSampler) { s.AdditionalHeaders = cloneStringMap(headers) }
}

func WithDeploymentSamplerRequestContext(requestContext map[string]any) DeploymentSamplerOption {
	return func(s *DeploymentSampler) { s.RequestContext = cleanSamplingContext(requestContext) }
}

func NewDeploymentSampler(inferenceURL, model, apiKey string, opts ...DeploymentSamplerOption) *DeploymentSampler {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.MaxConnsPerHost = 256
	transport.MaxIdleConns = 256
	transport.MaxIdleConnsPerHost = 64
	sampler := &DeploymentSampler{
		freeTierNotice: &rateLimitNotice{},
		InferenceURL:   strings.TrimRight(inferenceURL, "/"),
		Model:          model,
		APIKey:         apiKey,
		HTTPClient:     &http.Client{Timeout: 10 * time.Minute, Transport: transport},
		Now:            time.Now,
		Sleep:          time.Sleep,
		RetryJitter:    rand.Float64,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(sampler)
		}
	}
	if sampler.credentials == nil {
		sampler.credentials = &trainingCredentials{}
	}
	sampler.credentials.once.Do(func() { sampler.credentials.init(apiKey, sampler.InferenceURL, sampler.HTTPClient) })
	if sampler.CompletionRequester == nil {
		sampler.CompletionRequester = sampler.defaultCompletionRequest
	}
	if sampler.ConcurrencyController == nil && !sampler.backendManagedConcurrency {
		sampler.ConcurrencyController = NewAdaptiveConcurrencyController()
	}
	return sampler
}

type SampleOptions struct {
	IncludeRolloutTokens     bool
	R3TTLSeconds             *int
	N                        int
	MaxTokens                int
	Temperature              float64
	MaxSeqLen                int
	Logprobs                 bool
	Echo                     bool
	IncludeRoutingMatrix     bool
	Stop                     any
	Extra                    map[string]any
	TimeoutDiagnosticContext any
	SamplingContext          map[string]any
	PromptCacheKey           string
	AdditionalHeaders        map[string]string
	LogicalRequestID         string
}

const (
	SamplerHotloadRetryInterval = 5 * time.Second
	SamplerHotloadMaxRetries    = 10
	SamplerRetryMaxAttempts     = 7
	SamplerRetryBaseBackoff     = 2 * time.Second
	SamplerRetryMaxBackoff      = 30 * time.Second
)

var samplerRetryHTTPTransientCodes = map[int]bool{
	http.StatusInternalServerError: true,
	http.StatusRequestTimeout:      true,
	http.StatusTooManyRequests:     true,
	http.StatusBadGateway:          true,
	http.StatusServiceUnavailable:  true,
	http.StatusGatewayTimeout:      true,
}

type CompletionHTTPStatusError struct {
	StatusCode int
	Body       []byte
	Headers    http.Header
}

func (e *CompletionHTTPStatusError) RequestID() string { return extractSamplingRequestID(e.Headers) }

func (e *CompletionHTTPStatusError) Error() string {
	return fmt.Sprintf("completions: HTTP %d: %s", e.StatusCode, ParseAPIErrorBody(e.Body))
}

func (s *DeploymentSampler) SampleWithTokens(ctx context.Context, messages []map[string]string, opts ...SampleOptions) ([]SampledCompletion, error) {
	if s.Tokenizer == nil {
		return nil, fmt.Errorf("tokenizer is required for SampleWithTokens")
	}
	promptIDs, err := s.Tokenizer.ApplyChatTemplate(messages)
	if err != nil {
		return nil, err
	}
	return s.SampleWithPromptTokens(ctx, promptIDs, opts...)
}

func (s *DeploymentSampler) SampleWithPromptTokens(ctx context.Context, promptTokenIDs []int, opts ...SampleOptions) ([]SampledCompletion, error) {
	opt := sampleOptions(opts...)
	if opt.MaxSeqLen > 0 && len(promptTokenIDs) >= opt.MaxSeqLen {
		return nil, nil
	}
	stop, err := s.resolveStop(opt.Stop)
	if err != nil {
		return nil, err
	}
	if opt.N <= 0 {
		return nil, nil
	}
	if opt.N == 1 {
		return s.doOneCompletion(ctx, promptTokenIDs, opt, stop)
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	batches := make([][]SampledCompletion, opt.N)
	errs := make(chan error, opt.N)
	var wg sync.WaitGroup
	for i := 0; i < opt.N; i++ {
		wg.Add(1)
		go func(index int) {
			defer wg.Done()
			batch, err := s.doOneCompletion(ctx, promptTokenIDs, opt, stop)
			if err != nil {
				errs <- err
				cancel()
				return
			}
			batches[index] = batch
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			return nil, err
		}
	}
	var out []SampledCompletion
	for _, batch := range batches {
		out = append(out, batch...)
	}
	return out, nil
}

// SampleWithPromptTokensResult samples one exact token prompt and returns
// request-attributed serving facts in addition to the completions.
func (s *DeploymentSampler) SampleWithPromptTokensResult(ctx context.Context, promptTokenIDs []int, opts ...SampleOptions) (SampledRequestResult, error) {
	opt := sampleOptions(opts...)
	if opt.MaxSeqLen > 0 && len(promptTokenIDs) >= opt.MaxSeqLen {
		return SampledRequestResult{}, fmt.Errorf("prompt_token_ids already exhaust max_seq_len")
	}
	stop, err := s.resolveStop(opt.Stop)
	if err != nil {
		return SampledRequestResult{}, err
	}
	opt.N = 1
	return s.doOneCompletionResult(ctx, promptTokenIDs, opt, stop)
}

func (s *DeploymentSampler) DrainMetrics() []ServerMetrics {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := append([]ServerMetrics(nil), s.recentMetrics[s.recentMetricsNext:]...)
	out = append(out, s.recentMetrics[:s.recentMetricsNext]...)
	s.recentMetrics = nil
	s.recentMetricsNext = 0
	return out
}

func (s *DeploymentSampler) FiretitanSamplingClient() *FiretitanSamplingClient {
	return NewFiretitanSamplingClient(s)
}

type FiretitanSamplingClient struct {
	DeploymentSampler *DeploymentSampler
	mu                sync.Mutex
	closed            bool
	pending           map[uint64]context.CancelFunc
	nextRequest       uint64
	drained           chan struct{}
}

func NewFiretitanSamplingClient(sampler *DeploymentSampler) *FiretitanSamplingClient {
	return &FiretitanSamplingClient{DeploymentSampler: sampler}
}

func NewFiretitanSamplingClientForDeployment(inferenceURL, model, apiKey string, opts ...DeploymentSamplerOption) *FiretitanSamplingClient {
	return NewFiretitanSamplingClient(NewDeploymentSampler(inferenceURL, model, apiKey, opts...))
}

func (c *FiretitanSamplingClient) Sample(ctx context.Context, prompt []int, numSamples int, params FiretitanSamplingParams, opts ...FiretitanSampleOptions) (FiretitanSampleResponse, error) {
	if c == nil || c.DeploymentSampler == nil {
		return FiretitanSampleResponse{}, fmt.Errorf("FiretitanSamplingClient requires a DeploymentSampler")
	}
	ctx, finish, err := c.beginRequest(ctx)
	if err != nil {
		return FiretitanSampleResponse{}, err
	}
	defer finish()
	var opt FiretitanSampleOptions
	if len(opts) > 0 {
		opt = opts[0]
	}
	if opt.TopKPromptLogprobs != 0 {
		return FiretitanSampleResponse{}, fmt.Errorf("FiretitanSamplingClient does not support topk_prompt_logprobs yet")
	}

	maxTokens := 1024
	if params.MaxTokens != nil {
		maxTokens = *params.MaxTokens
	}
	temperature := 1.0
	if params.Temperature != nil {
		temperature = *params.Temperature
	}
	extra := map[string]any{}
	if params.SamplingMask != nil && params.SamplingMask != "" {
		extra["sampling_mask"] = params.SamplingMask
	}
	if params.Temperature != nil {
		extra["temperature"] = *params.Temperature
	}
	if params.SampleExtraTokens != nil && params.TopSamplingLogprobs != nil {
		return FiretitanSampleResponse{}, fmt.Errorf("extra and top sampling captures are mutually exclusive")
	}
	if params.SampleExtraTokens != nil {
		if *params.SampleExtraTokens < 1 || *params.SampleExtraTokens > 64 {
			return FiretitanSampleResponse{}, fmt.Errorf("sample_extra_tokens must be between 1 and 64")
		}
		extra["sample_extra_tokens"] = *params.SampleExtraTokens
	}
	if params.TopSamplingLogprobs != nil {
		if *params.TopSamplingLogprobs < 1 {
			return FiretitanSampleResponse{}, fmt.Errorf("top_sampling_logprobs must be positive")
		}
		extra["top_sampling_logprobs"] = *params.TopSamplingLogprobs
		extra["top_sampling_format"] = "parquet_v1"
	}
	if params.TopP != nil {
		extra["top_p"] = *params.TopP
	}
	if params.TopK != nil && *params.TopK >= 0 {
		extra["top_k"] = *params.TopK
	}
	if params.Seed != nil {
		extra["seed"] = *params.Seed
	}
	completions, err := c.DeploymentSampler.SampleWithPromptTokens(ctx, prompt, SampleOptions{
		N:                    numSamples,
		MaxTokens:            maxTokens,
		Temperature:          temperature,
		Stop:                 params.Stop,
		Logprobs:             true,
		Echo:                 opt.IncludePromptLogprobs,
		IncludeRolloutTokens: params.IncludeRolloutTokens,
		IncludeRoutingMatrix: params.IncludeRoutingMatrix,
		R3TTLSeconds:         params.R3TTLSeconds,
		Extra:                extra,
	})
	if err != nil {
		if cause := context.Cause(ctx); cause != nil {
			return FiretitanSampleResponse{}, cause
		}
		return FiretitanSampleResponse{}, err
	}

	response := FiretitanSampleResponse{Sequences: make([]FiretitanSampledSequence, 0, len(completions))}
	for _, completion := range completions {
		completionTokens := append([]int(nil), completion.FullTokens[completion.PromptLen:]...)
		completionLogprobs, usedFallback, err := firetitanBehaviorLogprobs(completion, temperature, extra)
		if err != nil {
			return FiretitanSampleResponse{}, err
		}
		if usedFallback {
			if len(completionTokens) > 0 {
				completion.discardRolloutTokens()
			}
			c.DeploymentSampler.warnMissingSamplingLogprobFallback()
		}
		if len(completionLogprobs) != len(completionTokens) {
			return FiretitanSampleResponse{}, fmt.Errorf("deployment response sampling_logprobs are not aligned with completion tokens (%d != %d)", len(completionLogprobs), len(completionTokens))
		}
		if completion.LogprobsEchoed && completion.InferenceLogprobs != nil {
			if completion.PromptLen == 0 {
				response.PromptLogprobs = []*float64{}
			} else {
				response.PromptLogprobs = make([]*float64, completion.PromptLen)
				for i := 1; i < completion.PromptLen && i <= len(completion.InferenceLogprobs); i++ {
					value := completion.InferenceLogprobs[i-1]
					response.PromptLogprobs[i] = &value
				}
			}
		}
		routingMatrices := append([]string(nil), completion.RoutingMatrices...)
		if completion.LogprobsEchoed {
			start := completion.PromptLen - 1
			if start < 0 {
				start = 0
			}
			if start <= len(routingMatrices) {
				routingMatrices = routingMatrices[start:]
			}
		}
		if routingMatrices != nil && len(routingMatrices) != len(completionTokens) {
			return FiretitanSampleResponse{}, fmt.Errorf("deployment response routing matrices are not aligned with completion tokens (%d != %d)", len(routingMatrices), len(completionTokens))
		}

		refs := completion.RoutingReferences
		if refs != nil {
			var err error
			refs, err = refs.Slice(completion.EchoedPromptLogprobCount, refs.Length)
			if err != nil {
				return FiretitanSampleResponse{}, err
			}
			if refs.Length != len(completionTokens) {
				return FiretitanSampleResponse{}, fmt.Errorf("routing references do not align with completion tokens")
			}
		}
		response.Sequences = append(response.Sequences, FiretitanSampledSequence{
			RoutingReferences:       refs,
			TopSamplingReferences:   completion.TopSamplingReferences,
			RolloutTokensReferences: completion.RolloutTokensReferences, RolloutTokensUnavailableReason: completion.RolloutTokensUnavailableReason,
			SamplingMaskReferences: completion.SamplingMaskReferences,
			SampleExtraReferences:  completion.SampleExtraReferences,
			StopReason:             firetitanStopReason(completion.FinishReason),
			Tokens:                 completionTokens,
			Logprobs:               completionLogprobs,
			RoutingMatrices:        routingMatrices,
		})
	}
	if !opt.IncludePromptLogprobs {
		response.PromptLogprobs = nil
	}
	return response, nil
}

func firetitanBehaviorLogprobs(completion SampledCompletion, temperature float64, extra map[string]any) ([]float64, bool, error) {
	start := 0
	if completion.LogprobsEchoed {
		start = completion.PromptLen - 1
		if start < 0 {
			start = 0
		}
	}
	if completion.SamplingLogprobs != nil {
		values := completion.SamplingLogprobs
		if start <= len(values) {
			values = values[start:]
		}
		if missingSamplingLogprobs(values) && temperature == 1 && samplingOptionsMatchRawDistribution(extra) {
			raw := append([]float64(nil), completion.InferenceLogprobs...)
			if start <= len(raw) {
				raw = raw[start:]
			}
			return raw, true, nil
		}
		out := make([]float64, len(values))
		for i, value := range values {
			if value == nil {
				return nil, false, fmt.Errorf("sampling response omitted logprobs.content[].sampling_logprob for a generated token")
			}
			out[i] = *value
		}
		return out, false, nil
	}
	if temperature != 1 || !samplingOptionsMatchRawDistribution(extra) {
		return nil, false, fmt.Errorf("sampling response omitted logprobs.content[].sampling_logprob while the behavior distribution differs from the raw model distribution")
	}
	values := append([]float64(nil), completion.InferenceLogprobs...)
	if start <= len(values) {
		values = values[start:]
	}
	return values, true, nil
}

func missingSamplingLogprobs(values []*float64) bool {
	for _, value := range values {
		if value != nil {
			return false
		}
	}
	return true
}

func (s *DeploymentSampler) warnMissingSamplingLogprobFallback() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.warnedMissingSamplingLogprob {
		return
	}
	s.warnedMissingSamplingLogprob = true
	log.Printf("Deployment response omitted logprobs.content[].sampling_logprob; falling back to raw logprob because the request uses full-distribution sampling (temperature=1, top_p=1, top_k=0)")
}

func samplingOptionsMatchRawDistribution(extra map[string]any) bool {
	for key, expected := range map[string]float64{
		"temperature": 1,
		"top_p":       1, "top_k": 0, "min_p": 0, "typical_p": 1,
		"frequency_penalty": 0, "presence_penalty": 0, "repetition_penalty": 1,
		"cycle_multiplier": 0, "min_tokens": 0,
	} {
		if value, provided := extra[key]; provided {
			data, err := json.Marshal(value)
			if err != nil {
				return false
			}
			got, err := strconv.ParseFloat(string(data), 64)
			if err != nil || got != expected {
				return false
			}
		}
	}
	for _, key := range []string{"ignore_eos", "watermark"} {
		if value, provided := extra[key]; provided && value != false {
			return false
		}
	}
	for _, key := range []string{"dynamic_temperature", "mirostat_target", "fw_grammar", "grammar",
		"guided_decoding", "forced_generation", "acceptance_probs_override", "cactus_delta"} {
		if extra[key] != nil {
			return false
		}
	}
	if bias := extra["logit_bias"]; bias != nil {
		value := reflect.ValueOf(bias)
		if value.Kind() != reflect.Map || value.Len() != 0 {
			return false
		}
	}
	if format := extra["response_format"]; format != nil {
		data, err := json.Marshal(format)
		if err != nil || string(data) != `{"type":"text"}` {
			return false
		}
	}
	return true
}

func (c *FiretitanSamplingClient) ComputeLogprobs(ctx context.Context, prompt []int) ([]*float64, error) {
	maxTokens := 1
	temperature := 1.0
	topP := 1.0
	response, err := c.Sample(ctx, prompt, 1, FiretitanSamplingParams{
		MaxTokens:   &maxTokens,
		Temperature: &temperature,
		TopP:        &topP,
	}, FiretitanSampleOptions{IncludePromptLogprobs: true})
	if err != nil {
		return nil, err
	}
	return response.PromptLogprobs, nil
}

func (c *FiretitanSamplingClient) GetTokenizer() (DeploymentTokenizer, error) {
	if c == nil || c.DeploymentSampler == nil || c.DeploymentSampler.Tokenizer == nil {
		return nil, fmt.Errorf("DeploymentSampler was created without a tokenizer")
	}
	return c.DeploymentSampler.Tokenizer, nil
}

func (c *FiretitanSamplingClient) GetBaseModel() string {
	if c == nil || c.DeploymentSampler == nil {
		return ""
	}
	return c.DeploymentSampler.Model
}

func (c *FiretitanSamplingClient) GetTelemetry() any {
	return nil
}

// SamplingClientClosedError means a closed sampler cancelled this request.
// The caller may resubmit on a live sampler after the old call returns.
type SamplingClientClosedError struct{}

func (*SamplingClientClosedError) Error() string {
	return "FiretitanSamplingClient is closed; resubmit on a live sampling client"
}

type SamplingCloseOptions struct {
	Drain        bool
	DrainTimeout time.Duration
}

// Close rejects new calls immediately. Drain optionally lets in-flight calls
// finish in the background, with a one-hour default before cancellation.
func (c *FiretitanSamplingClient) Close(options ...SamplingCloseOptions) {
	if c == nil {
		return
	}
	var opt SamplingCloseOptions
	if len(options) > 0 {
		opt = options[0]
	}
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return
	}
	c.closed = true
	if c.drained == nil {
		c.drained = make(chan struct{})
	}
	if len(c.pending) == 0 {
		close(c.drained)
	}
	drained := c.drained
	c.mu.Unlock()
	shutdown := func() {
		c.mu.Lock()
		for _, cancel := range c.pending {
			cancel()
		}
		sampler := c.DeploymentSampler
		c.mu.Unlock()
		if sampler != nil {
			sampler.Close()
		}
	}
	if opt.Drain {
		timeout := opt.DrainTimeout
		if timeout == 0 {
			timeout = time.Hour
		}
		go func() {
			timer := time.NewTimer(timeout)
			defer timer.Stop()
			select {
			case <-drained:
			case <-timer.C:
			}
			shutdown()
		}()
		return
	}
	shutdown()
}

func (c *FiretitanSamplingClient) beginRequest(parent context.Context) (context.Context, func(), error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, nil, &SamplingClientClosedError{}
	}
	ctx, cancel := context.WithCancelCause(parent)
	if c.pending == nil {
		c.pending = map[uint64]context.CancelFunc{}
	}
	c.nextRequest++
	id := c.nextRequest
	c.pending[id] = func() { cancel(&SamplingClientClosedError{}) }
	finish := func() {
		cancel(nil)
		c.mu.Lock()
		delete(c.pending, id)
		if c.closed && len(c.pending) == 0 {
			close(c.drained)
		}
		c.mu.Unlock()
	}
	return ctx, finish, nil
}

func (c *FiretitanSamplingClient) ensureOpen() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return &SamplingClientClosedError{}
	}
	return nil
}

func (s *DeploymentSampler) Close() {
	if s == nil || s.HTTPClient == nil || s.HTTPClient.Transport == nil {
		return
	}
	if transport, ok := s.HTTPClient.Transport.(interface{ CloseIdleConnections() }); ok {
		transport.CloseIdleConnections()
	}
}

func (s *DeploymentSampler) doOneCompletion(ctx context.Context, promptIDs []int, opt SampleOptions, stop []string) ([]SampledCompletion, error) {
	result, err := s.doOneCompletionResult(ctx, promptIDs, opt, stop)
	if err != nil {
		return nil, err
	}
	return result.Completions, nil
}

func (s *DeploymentSampler) doOneCompletionResult(ctx context.Context, promptIDs []int, opt SampleOptions, stop []string) (SampledRequestResult, error) {
	backoff := SamplerRetryBaseBackoff
	logicalRequestID := opt.LogicalRequestID
	if logicalRequestID == "" {
		logicalRequestID = newSamplingRequestID()
	}
	requestStarted := s.Now()
	serverAttempts := make([]SampledServerAttempt, 0, SamplerRetryMaxAttempts)
	requestContext := cleanSamplingContext(s.RequestContext)
	for key, value := range cleanSamplingContext(opt.SamplingContext) {
		requestContext[key] = value
	}
	for attempt := 1; attempt <= SamplerRetryMaxAttempts; attempt++ {
		if s.backendManagedConcurrency && s.ConcurrencyController != nil {
			return SampledRequestResult{}, fmt.Errorf("backend-managed concurrency cannot be combined with a client concurrency controller")
		}
		if s.ConcurrencyController != nil {
			if err := s.ConcurrencyController.Acquire(ctx); err != nil {
				outcome := "failed"
				if errors.Is(err, context.Canceled) {
					outcome = "cancelled"
				}
				serverAttempts = append(serverAttempts, SampledServerAttempt{Index: attempt, Outcome: outcome, ErrorKind: classifySamplerError(err)})
				return SampledRequestResult{}, err
			}
		}
		var metrics *ServerMetrics
		attemptStarted := time.Now()
		result, serverMetrics, err := s.CompletionRequester(ctx, promptIDs, CompletionRequestOptions{
			MaxTokens:            opt.MaxTokens,
			Temperature:          opt.Temperature,
			RawOutput:            false,
			Logprobs:             opt.Logprobs,
			Echo:                 opt.Echo,
			IncludeRolloutTokens: opt.IncludeRolloutTokens,
			IncludeRoutingMatrix: opt.IncludeRoutingMatrix,
			R3TTLSeconds:         opt.R3TTLSeconds,
			Stop:                 stop,
			Extra:                cloneAnyMap(opt.Extra),
			LogicalRequestID:     logicalRequestID,
			PromptCacheKey:       opt.PromptCacheKey,
			AdditionalHeaders:    cloneStringMap(opt.AdditionalHeaders),
		})
		if err == nil {
			status := http.StatusOK
			serverMetrics.HTTPStatusCode = &status
			retryAttempt := attempt
			serverMetrics.RetryAttempt = &retryAttempt
			metrics = &serverMetrics
		} else {
			var statusErr *CompletionHTTPStatusError
			if errors.As(err, &statusErr) {
				observed := ServerMetricsFromHTTPHeaders(statusErr.Headers)
				status := statusErr.StatusCode
				observed.HTTPStatusCode = &status
				retryAttempt := attempt
				observed.RetryAttempt = &retryAttempt
				metrics = &observed
			} else {
				var netErr net.Error
				if errors.As(err, &netErr) {
					retryAttempt := attempt
					metrics = &ServerMetrics{TransportError: true, RetryAttempt: &retryAttempt}
				}
			}
		}

		if err != nil && !errors.Is(err, context.Canceled) {
			if metrics == nil {
				metrics = &ServerMetrics{RetryAttempt: intPointer(attempt)}
			}
			metrics.Error = err.Error()
			var truncation *SSETruncationError
			if errors.As(err, &truncation) {
				metrics.HTTPStatusCode = intPointer(200)
				metrics.Error = "SSE truncation"
			}
		}
		if metrics != nil {
			metrics.ClientRequestStartedAt = attemptStarted
		}
		if s.ConcurrencyController != nil {
			controllerMetrics := metrics
			if err != nil && !samplerRetryableCompletionError(err) {
				controllerMetrics = nil
			}
			var truncation *SSETruncationError
			if errors.As(err, &truncation) {
				controllerMetrics = nil
			}
			s.ConcurrencyController.Release(controllerMetrics)
		}
		if err != nil && !errors.Is(err, context.Canceled) {
			s.recordAttemptMetrics(metrics)
		}
		if err == nil {
			var echoLast *int
			if value, ok := opt.Extra["echo_last"]; ok {
				n, valid := intFromStrictAny(value)
				if !valid || n < 0 {
					return SampledRequestResult{}, fmt.Errorf("echo_last must be a nonnegative integer")
				}
				echoLast = &n
			}
			completions, parseErr := s.parseCompletionsResult(result, promptIDs, opt.MaxSeqLen, opt.Logprobs, opt.IncludeRoutingMatrix, opt.Echo, echoLast, floatFromAny(opt.Extra["top_sampling_logprobs"]) > 0, opt.Extra["sampling_mask"] == "parquet_v1" || opt.Extra["sampling_mask"] == true, floatFromAny(opt.Extra["sample_extra_tokens"]) > 0, opt.IncludeRolloutTokens)
			upstreamResponseID := stringFromAny(result["id"])
			if parseErr != nil {
				metrics.Error = parseErr.Error()
				s.recordAttemptMetrics(metrics)
				serverAttempts = append(serverAttempts, sampledServerAttempt(attempt, "failed", parseErr, metrics, upstreamResponseID))
				return SampledRequestResult{}, parseErr
			}
			if opt.Logprobs && opt.Temperature == 1 && samplingOptionsMatchRawDistribution(opt.Extra) {
				for i := range completions {
					completion := &completions[i]
					if len(completion.InferenceLogprobs) == 0 || !missingSamplingLogprobs(completion.SamplingLogprobs) {
						continue
					}
					s.warnMissingSamplingLogprobFallback()
					if completion.CompletionLen > 0 {
						completion.discardRolloutTokens()
					}
					completion.SamplingLogprobs = make([]*float64, len(completion.InferenceLogprobs))
					for j, logprob := range completion.InferenceLogprobs {
						completion.SamplingLogprobs[j] = &logprob
					}
				}
			}
			s.recordAttemptMetrics(metrics)
			serverAttempts = append(serverAttempts, sampledServerAttempt(attempt, "succeeded", nil, metrics, upstreamResponseID))
			return SampledRequestResult{
				Completions:        completions,
				ServerMetrics:      cloneServerMetrics(metrics),
				LogicalRequestID:   logicalRequestID,
				Attempts:           attempt,
				WallSeconds:        s.Now().Sub(requestStarted).Seconds(),
				UpstreamResponseID: upstreamResponseID,
				ServerAttempts:     append([]SampledServerAttempt(nil), serverAttempts...),
			}, nil
		}
		outcome := "retryable_error"
		if errors.Is(err, context.Canceled) {
			outcome = "cancelled"
		} else if !samplerRetryableCompletionError(err) {
			outcome = "failed"
		}
		serverAttempts = append(serverAttempts, sampledServerAttempt(attempt, outcome, err, metrics, ""))
		if outcome != "retryable_error" {
			if errors.Is(err, context.Canceled) {
				return SampledRequestResult{}, err
			}
			var upstream *UpstreamStreamError
			if !errors.As(err, &upstream) {
				return SampledRequestResult{}, err
			}
			base := s.samplingRequestError(err, logicalRequestID, attempt, requestContext, promptIDs, opt)
			base.ServerAttempts = append([]SampledServerAttempt(nil), serverAttempts...)
			return SampledRequestResult{}, base
		}
		if attempt == SamplerRetryMaxAttempts {
			if observer, ok := s.ConcurrencyController.(interface{ NoteRetryExhausted(*ServerMetrics) }); ok {
				observer.NoteRetryExhausted(metrics)
			}
			base := s.samplingRequestError(err, logicalRequestID, attempt, requestContext, promptIDs, opt)
			base.ServerAttempts = append([]SampledServerAttempt(nil), serverAttempts...)
			if samplerTimeoutLikeError(err) {
				base.Message = s.timeoutDiagnostic(err.Error(), promptIDs, opt, true)
				return SampledRequestResult{}, &DeploymentSamplerTimeoutError{SamplingRequestError: *base}
			}
			return SampledRequestResult{}, base
		}
		delay := s.retryBackoffDelay(backoff)
		var statusErr *CompletionHTTPStatusError
		if errors.As(err, &statusErr) {
			s.freeTierNotice.observe(statusErr.StatusCode, statusErr.Headers, statusErr.Body)
			if retryAfter := ParseRetryAfter(&http.Response{Header: statusErr.Headers}, s.Now()); retryAfter != nil && *retryAfter > delay {
				delay = *retryAfter
			}
		}
		if delay > SamplerRetryMaxBackoff {
			delay = SamplerRetryMaxBackoff
		}
		s.Sleep(delay)
		backoff *= 2
		if backoff > SamplerRetryMaxBackoff {
			backoff = SamplerRetryMaxBackoff
		}
	}
	return SampledRequestResult{}, fmt.Errorf("unreachable: sampler retry loop exited")
}

func sampledServerAttempt(index int, outcome string, err error, metrics *ServerMetrics, upstreamResponseID string) SampledServerAttempt {
	var evidence *CompletionResponseError
	if errors.As(err, &evidence) && upstreamResponseID == "" {
		upstreamResponseID = evidence.UpstreamResponseID
	}
	attempt := SampledServerAttempt{
		Index:              index,
		Outcome:            outcome,
		UpstreamResponseID: upstreamResponseID,
		ServerMetrics:      cloneServerMetrics(metrics),
	}
	if metrics != nil {
		attempt.StatusCode = cloneIntPointer(metrics.HTTPStatusCode)
		attempt.ResponseRequestID = metrics.ResponseRequestID
	}
	if err != nil {
		attempt.ErrorKind = classifySamplerError(err)
		var statusErr *CompletionHTTPStatusError
		if errors.As(err, &statusErr) {
			status := statusErr.StatusCode
			attempt.StatusCode = &status
			attempt.ResponseRequestID = statusErr.RequestID()
		}
	}
	return attempt
}

func cloneServerMetrics(metrics *ServerMetrics) *ServerMetrics {
	if metrics == nil {
		return nil
	}
	out := *metrics
	out.NumConcurrentRequests = cloneIntPointer(metrics.NumConcurrentRequests)
	out.CachedPromptTokens = cloneIntPointer(metrics.CachedPromptTokens)
	out.PromptTokens = cloneIntPointer(metrics.PromptTokens)
	out.HTTPStatusCode = cloneIntPointer(metrics.HTTPStatusCode)
	out.RetryAttempt = cloneIntPointer(metrics.RetryAttempt)
	out.PrefillQueueDuration = cloneFloatPointer(metrics.PrefillQueueDuration)
	out.GenerationQueueDuration = cloneFloatPointer(metrics.GenerationQueueDuration)
	out.ServerTTFT = cloneFloatPointer(metrics.ServerTTFT)
	out.ServerProcessingTime = cloneFloatPointer(metrics.ServerProcessingTime)
	out.TokenizerQueueDuration = cloneFloatPointer(metrics.TokenizerQueueDuration)
	out.TokenizerDuration = cloneFloatPointer(metrics.TokenizerDuration)
	out.PrefillDuration = cloneFloatPointer(metrics.PrefillDuration)
	out.GenerationDuration = cloneFloatPointer(metrics.GenerationDuration)
	out.ClientTTFT = cloneFloatPointer(metrics.ClientTTFT)
	out.ClientLatency = cloneFloatPointer(metrics.ClientLatency)
	out.CompletionTokens = cloneIntPointer(metrics.CompletionTokens)
	return &out
}

func cloneFloatPointer(value *float64) *float64 {
	if value == nil {
		return nil
	}
	out := *value
	return &out
}

func classifySamplerError(err error) string {
	var upstream *UpstreamStreamError
	if errors.As(err, &upstream) {
		return "upstream_stream"
	}
	var protocol *SSEProtocolError
	if errors.As(err, &protocol) {
		return "sse_protocol"
	}
	if err == nil {
		return ""
	}
	var statusErr *CompletionHTTPStatusError
	if errors.As(err, &statusErr) {
		if statusErr.StatusCode == http.StatusRequestTimeout || statusErr.StatusCode == http.StatusGatewayTimeout {
			return "timeout"
		}
		return "http_status"
	}
	if samplerTimeoutLikeError(err) {
		return "timeout"
	}
	var truncation *SSETruncationError
	if errors.As(err, &truncation) {
		return "sse_truncation"
	}
	var netErr net.Error
	if errors.As(err, &netErr) {
		return "connection"
	}
	if errors.Is(err, context.Canceled) {
		return "cancelled"
	}
	return fmt.Sprintf("%T", err)
}

var samplingContextKeys = []string{"session", "run", "checkpoint", "step", "group", "item"}

func cleanSamplingContext(raw map[string]any) map[string]any {
	out := map[string]any{}
	for _, key := range samplingContextKeys {
		if value, ok := raw[key]; ok && value != nil {
			out[key] = value
		}
	}
	return out
}

func newSamplingRequestID() string {
	var id [16]byte
	if _, err := cryptorand.Read(id[:]); err == nil {
		return fmt.Sprintf("%x", id[:])
	}
	return fmt.Sprintf("sampling-%d", time.Now().UnixNano())
}

func extractSamplingRequestID(headers http.Header) string {
	for _, name := range []string{"X-Request-Id", "X-Fireworks-Request-Id", "Cf-Ray"} {
		if value := headers.Get(name); value != "" {
			return boundedCorrelation(value)
		}
	}
	return ""
}

func (s *DeploymentSampler) samplingRequestError(err error, logicalRequestID string, attempts int, requestContext map[string]any, promptIDs []int, opt SampleOptions) *SamplingRequestError {
	result := &SamplingRequestError{
		LogicalRequestID: logicalRequestID,
		Model:            s.Model,
		Attempts:         attempts,
		Context:          cleanSamplingContext(requestContext),
		Err:              err,
	}
	var statusErr *CompletionHTTPStatusError
	if errors.As(err, &statusErr) {
		result.FinalStatus = statusErr.StatusCode
		if statusErr.StatusCode == http.StatusRequestTimeout || statusErr.StatusCode == http.StatusGatewayTimeout {
			result.FinalErrorKind = "timeout"
		} else {
			result.FinalErrorKind = "http_status"
		}
		result.RequestID = statusErr.RequestID()
		if isServerlessGatewayURL(s.InferenceURL) {
			var body map[string]any
			if json.Unmarshal(statusErr.Body, &body) == nil {
				result.SourceError = ParseServerlessGatewaySourceError(body)
			}
		}
	} else if samplerTimeoutLikeError(err) {
		result.FinalErrorKind = "timeout"
	} else {
		var truncation *SSETruncationError
		if errors.As(err, &truncation) {
			result.FinalErrorKind = "sse_truncation"
		} else {
			result.FinalErrorKind = "connection"
		}
	}
	var evidence *CompletionResponseError
	if errors.As(err, &evidence) {
		result.WireStatus = intPointer(evidence.StatusCode)
		result.RequestID = extractSamplingRequestID(evidence.Headers)
		result.UpstreamResponseID = evidence.UpstreamResponseID
	}
	var upstream *UpstreamStreamError
	if errors.As(err, &upstream) {
		result.FinalStatus = upstream.Status
		result.FinalErrorKind = "upstream_stream"
		result.UpstreamErrorCode = upstream.Code
		result.UpstreamErrorType = upstream.Type
		result.UpstreamFinishReason = upstream.FinishReason
	}
	exhausted := attempts >= SamplerRetryMaxAttempts && samplerRetryableCompletionError(err)
	result.RetryBudgetExhausted = &exhausted
	return result
}

func isServerlessGatewayURL(value string) bool {
	parsed, err := url.Parse(value)
	if err != nil {
		return false
	}
	route := "/training/v1/serverless"
	return parsed.Path == route || strings.HasPrefix(parsed.Path, route+"/")
}

func samplerTimeoutLikeError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return true
	}
	var statusErr *CompletionHTTPStatusError
	if errors.As(err, &statusErr) {
		return statusErr.StatusCode == http.StatusRequestTimeout || statusErr.StatusCode == http.StatusGatewayTimeout
	}
	return false
}

func (s *DeploymentSampler) timeoutDiagnostic(label string, promptIDs []int, opt SampleOptions, exhausted bool) string {
	httpTimeout := "600s"
	if s.HTTPClient != nil && s.HTTPClient.Timeout > 0 {
		httpTimeout = fmt.Sprintf("%.0fs", s.HTTPClient.Timeout.Seconds())
	}
	summary := "DeploymentSampler request hit a timeout-like transient."
	if exhausted {
		summary = "DeploymentSampler request failed after exhausting retries on a timeout-like error."
	}
	fields := []string{
		summary,
		"raw_error=" + label,
		"model=" + s.Model,
		fmt.Sprintf("prompt_tokens=%d", len(promptIDs)),
		fmt.Sprintf("max_tokens=%d", opt.MaxTokens),
		"http_timeout=" + httpTimeout,
	}
	contextFields, isRLRollout := formatTimeoutDiagnosticContext(opt.TimeoutDiagnosticContext)
	if exhausted {
		if window := concurrencyWindowSize(s.ConcurrencyController); window != "" {
			fields = append(fields, "sampler_concurrency_window="+window)
		}
		fields = append(fields, contextFields...)
		fields = append(fields, s.recentMetricsDiagnostic()...)
		if isRLRollout {
			fields = append(fields, "RL rollout context detected. If recent queue/TTFT metrics are high, rollout sampling may be exceeding sampler capacity.")
			fields = append(fields, "Check recent queue/TTFT metrics. If they are elevated, reduce rollout concurrency and/or max_completion_tokens, or increase sampler capacity; otherwise investigate gateway, network, or client timeout limits.")
		} else {
			fields = append(fields, "Check serving queue/TTFT metrics, gateway timeout limits, network stability, and request shape before changing capacity.")
		}
	} else if isRLRollout {
		for _, field := range contextFields {
			if strings.HasPrefix(field, "max_concurrency_rollout_sample=") {
				fields = append(fields, field)
			}
		}
		fields = append(fields, "If this repeats and serving queue/TTFT metrics are high, reduce rollout concurrency/completion tokens or increase sampler capacity.")
	}
	return strings.Join(fields, " ")
}

func formatTimeoutDiagnosticContext(contextValue any) ([]string, bool) {
	contextMap, ok := contextValue.(map[string]any)
	if !ok {
		return nil, false
	}
	keys := make([]string, 0, len(contextMap))
	for key, value := range contextMap {
		if value != nil {
			keys = append(keys, key)
		}
	}
	sort.Strings(keys)
	fields := make([]string, 0, len(keys))
	isRLRollout := false
	for _, key := range keys {
		value := contextMap[key]
		if key == "workload" && (value == "async_rl_rollout" || value == "rl_rollout") {
			isRLRollout = true
		}
		fields = append(fields, fmt.Sprintf("%s=%v", key, value))
	}
	return fields, isRLRollout
}

func concurrencyWindowSize(controller SamplingConcurrencyController) string {
	if withWindow, ok := controller.(interface{ WindowSize() int }); ok {
		return fmt.Sprint(withWindow.WindowSize())
	}
	return ""
}

func (s *DeploymentSampler) recentMetricsDiagnostic() []string {
	s.mu.Lock()
	recent := []ServerMetrics{}
	cutoff := s.Now().Add(-10 * time.Minute)
	for _, record := range s.diagnosticMetrics {
		if !record.At.Before(cutoff) {
			recent = append(recent, record.Metrics)
		}
	}
	s.mu.Unlock()
	if len(recent) > 32 {
		recent = recent[len(recent)-32:]
	}
	if len(recent) == 0 {
		return nil
	}
	var prefill, generation, ttft []float64
	var concurrent []int
	for _, metric := range recent {
		if metric.PrefillQueueDuration != nil {
			prefill = append(prefill, *metric.PrefillQueueDuration)
		}
		if metric.GenerationQueueDuration != nil {
			generation = append(generation, *metric.GenerationQueueDuration)
		}
		if metric.ClientTTFT != nil {
			ttft = append(ttft, *metric.ClientTTFT)
		}
		if metric.NumConcurrentRequests != nil {
			concurrent = append(concurrent, *metric.NumConcurrentRequests)
		}
	}
	var fields []string
	if value, ok := p95(prefill); ok {
		fields = append(fields, fmt.Sprintf("recent_prefill_queue_p95=%.1fs", value))
	}
	if value, ok := p95(generation); ok {
		fields = append(fields, fmt.Sprintf("recent_generation_queue_p95=%.1fs", value))
	}
	if value, ok := p95(ttft); ok {
		fields = append(fields, fmt.Sprintf("recent_client_ttft_p95=%.1fs", value))
	}
	if len(concurrent) > 0 {
		maxConcurrent := concurrent[0]
		for _, value := range concurrent[1:] {
			if value > maxConcurrent {
				maxConcurrent = value
			}
		}
		fields = append(fields, fmt.Sprintf("recent_concurrent_requests_max=%d", maxConcurrent))
	}
	return fields
}

func p95(values []float64) (float64, bool) {
	if len(values) == 0 {
		return 0, false
	}
	sort.Float64s(values)
	index := int(math.Ceil(0.95*float64(len(values)))) - 1
	if index < 0 {
		index = 0
	}
	if index >= len(values) {
		index = len(values) - 1
	}
	return values[index], true
}

func (s *DeploymentSampler) retryBackoffDelay(backoff time.Duration) time.Duration {
	jitter := 0.5
	if s.RetryJitter != nil {
		jitter = s.RetryJitter()
	}
	if jitter < 0 {
		jitter = 0
	} else if jitter > 1 {
		jitter = 1
	}
	return time.Duration(float64(backoff) * (0.5 + jitter))
}

func (s *DeploymentSampler) ParseCompletionsResult(result map[string]any, promptIDs []int, maxSeqLen int, userRequestedLogprobs, routingRequested, echoMode bool) ([]SampledCompletion, error) {
	return s.ParseCompletionsResultWithEchoLast(result, promptIDs, maxSeqLen, userRequestedLogprobs, routingRequested, echoMode, nil)
}
func (s *DeploymentSampler) ParseCompletionsResultWithEchoLast(result map[string]any, promptIDs []int, maxSeqLen int, userRequestedLogprobs, routingRequested, echoMode bool, echoLast *int) ([]SampledCompletion, error) {
	return s.parseCompletionsResult(result, promptIDs, maxSeqLen, userRequestedLogprobs, routingRequested, echoMode, echoLast, false)
}
func (s *DeploymentSampler) parseCompletionsResult(result map[string]any, promptIDs []int, maxSeqLen int, userRequestedLogprobs, routingRequested, echoMode bool, echoLast *int, topSamplingRequested bool, samplingMask ...bool) ([]SampledCompletion, error) {
	if echoLast != nil && *echoLast < 0 {
		return nil, fmt.Errorf("echo_last must be nonnegative")
	}

	choices, _ := result["choices"].([]any)
	completions := make([]SampledCompletion, 0, len(choices))
	for _, item := range choices {
		choice, _ := item.(map[string]any)
		if choice == nil {
			continue
		}
		text := stringFromAny(choice["text"])
		finishReason := stringOrDefault(choice["finish_reason"], "unknown")
		raw, _ := choice["raw_output"].(map[string]any)
		if raw == nil {
			raw = map[string]any{}
		}
		completionIDs, ok := intSliceFromAny(choice["token_ids"])
		if !ok {
			completionIDs, ok = intSliceFromAny(raw["completion_token_ids"])
		}
		if !ok {
			return nil, fmt.Errorf("%s", FormatSDKError(
				"Deployment did not return completion token IDs",
				fmt.Sprintf("The API response is missing completion token IDs. Got choice keys: %v", mapKeys(choice)),
				"Use a deployment that returns incremental token IDs and server prompt IDs.",
				SDKErrorFormatOptions{DocsURL: DocsSDK, ShowSupport: true},
			))
		}

		var tokenLogprobs []float64
		var samplingLogprobs []*float64
		if userRequestedLogprobs {
			tokenLogprobs, _ = ExtractLogprobs(choice)
			samplingLogprobs, _ = ExtractSamplingLogprobs(choice)
		}

		var refs *RoutingReferences
		if routingRequested {
			format := stringOrDefault(choice["routing_matrix_format"], "base64_inline")
			if format == "parquet_v1" {
				_, store, _ := s.routingBinding()
				if store == "" || choice["r3_store_id"] != store {
					return nil, fmt.Errorf("Parquet R3 requires a compatible trainer storage binding")
				}
				var err error
				refs, err = ParseRoutingReferences(choice["routing_references"])
				if err != nil {
					return nil, err
				}
				for _, file := range refs.Files {
					if file["store_id"] != store {
						return nil, fmt.Errorf("R3 reference belongs to a different storage domain")
					}
				}
			} else {
				return nil, fmt.Errorf("unsupported R3 format")
			}
		}
		var maskRefs, topRefs, extraRefs *RoutingReferences
		for _, capture := range []struct {
			requested bool
			column    string
			dst       **RoutingReferences
		}{
			{topSamplingRequested, "top_sampling", &topRefs},
			{len(samplingMask) > 0 && samplingMask[0], "sampling_mask", &maskRefs},
			{len(samplingMask) > 1 && samplingMask[1], "sample_extra", &extraRefs},
		} {
			if !capture.requested {
				continue
			}
			_, store, _ := s.routingBinding()
			if choice[capture.column+"_format"] != "parquet_v1" || store == "" || choice["r3_store_id"] != store {
				return nil, fmt.Errorf("missing Parquet %s capture in trainer storage", capture.column)
			}
			value, err := ParseRoutingReferences(choice[capture.column+"_references"])
			if err != nil {
				return nil, err
			}
			for _, file := range value.Files {
				if file["store_id"] != store {
					return nil, fmt.Errorf("%s storage domain mismatch", capture.column)
				}
			}
			*capture.dst = value
		}
		promptForFull := append([]int(nil), promptIDs...)
		if expanded, ok := intSliceFromAny(choice["prompt_token_ids"]); ok {
			promptForFull = expanded
		} else if expanded, ok := intSliceFromAny(raw["prompt_token_ids"]); ok {
			promptForFull = expanded
		}

		logprobsEchoed := false
		echoedCount := 0
		echoCount := 0
		if echoMode {
			echoCount = len(promptForFull)
		}
		if echoLast != nil {
			echoCount = minInt(*echoLast, len(promptForFull))
		}
		if echoCount > 0 {
			if !intSlicePrefixEqual(completionIDs, promptForFull[len(promptForFull)-echoCount:]) {
				return nil, fmt.Errorf("Echo response format mismatch: echoed suffix differs from prompt token IDs")
			}
			expected := len(completionIDs)
			for _, n := range []int{optionalLength(tokenLogprobs), optionalLength(samplingLogprobs)} {
				if n >= 0 && n != expected {
					return nil, fmt.Errorf("Echo response arrays do not align with returned token IDs")
				}
			}
			if refs != nil && refs.Length != expected {
				return nil, fmt.Errorf("Echo routing references do not align with returned token IDs")
			}
			drop := 0
			if echoCount == len(promptForFull) {
				drop = 1
			}
			if extraRefs != nil && extraRefs.Length == len(completionIDs) {
				extraRefs, _ = extraRefs.Slice(echoCount, extraRefs.Length)
			}
			if maskRefs != nil && maskRefs.Length == len(completionIDs) {
				maskRefs, _ = maskRefs.Slice(echoCount, maskRefs.Length)
			}
			if topRefs != nil && topRefs.Length == len(completionIDs) {
				topRefs, _ = topRefs.Slice(echoCount, topRefs.Length)
			}
			completionIDs = completionIDs[echoCount:]
			echoedCount = echoCount - drop
			logprobsEchoed = tokenLogprobs != nil || samplingLogprobs != nil
			if tokenLogprobs != nil {
				tokenLogprobs = tokenLogprobs[drop:]
			}
			if samplingLogprobs != nil {
				samplingLogprobs = samplingLogprobs[drop:]
			}
			if refs != nil {
				refs, _ = refs.Slice(drop, refs.Length)
			}
		}

		if extraRefs != nil && extraRefs.Length != len(completionIDs) {
			return nil, fmt.Errorf("extra sampling references do not align with completion tokens")
		}
		if maskRefs != nil && maskRefs.Length != len(completionIDs) {
			return nil, fmt.Errorf("sampling-mask references do not align with completion tokens")
		}
		if topRefs != nil && topRefs.Length != len(completionIDs) {
			return nil, fmt.Errorf("top-K references do not align with completion tokens")
		}
		fullTokens := append(append([]int(nil), promptForFull...), completionIDs...)
		if maxSeqLen > 0 && len(fullTokens) > maxSeqLen {
			continue
		}
		var rollout *RoutingReferences
		var reason string
		_, hasRefs := choice["rollout_tokens_references"]
		_, hasFormat := choice["rollout_tokens_format"]
		if hasRefs || hasFormat {
			_, store, _ := s.routingBinding()
			if store == "" || choice["r3_store_id"] != store || choice["rollout_tokens_format"] != "parquet_v1" || !hasRefs {
				return nil, fmt.Errorf("incomplete or mismatched rollout tokens capture")
			}
			var err error
			rollout, err = ValidateRolloutTokensReferences(choice["rollout_tokens_references"], store, time.Time{}, 0)
			if err != nil {
				return nil, err
			}
			if rollout.Length != len(fullTokens) {
				return nil, fmt.Errorf("rollout references do not align with full token IDs")
			}
		} else if len(samplingMask) > 2 && samplingMask[2] {
			reason = "not_returned_by_deployment"
		}
		completions = append(completions, SampledCompletion{
			RolloutTokensReferences: rollout, RolloutTokensUnavailableReason: reason,
			Text:                     text,
			FullTokens:               fullTokens,
			PromptLen:                len(promptForFull),
			FinishReason:             finishReason,
			CompletionLen:            len(completionIDs),
			InferenceLogprobs:        tokenLogprobs,
			SamplingLogprobs:         samplingLogprobs,
			LogprobsEchoed:           logprobsEchoed,
			RoutingReferences:        refs,
			TopSamplingReferences:    topRefs,
			SamplingMaskReferences:   maskRefs,
			SampleExtraReferences:    extraRefs,
			EchoedPromptLogprobCount: echoedCount,
		})
	}
	return completions, nil
}

func ExtractSamplingLogprobs(choice map[string]any) ([]*float64, bool) {
	lpData, _ := choice["logprobs"].(map[string]any)
	content, _ := lpData["content"].([]any)
	if len(content) == 0 {
		return nil, false
	}
	out := make([]*float64, 0, len(content))
	for _, item := range content {
		token, _ := item.(map[string]any)
		value, ok := token["sampling_logprob"]
		if !ok || value == nil {
			out = append(out, nil)
			continue
		}
		parsed := floatFromAny(value)
		out = append(out, &parsed)
	}
	return out, true
}

func ExtractLogprobs(choice map[string]any) ([]float64, bool) {
	lpData, _ := choice["logprobs"].(map[string]any)
	if lpData == nil {
		return nil, false
	}
	content, _ := lpData["content"].([]any)
	if len(content) == 0 {
		return nil, false
	}
	out := make([]float64, 0, len(content))
	for _, item := range content {
		token, _ := item.(map[string]any)
		value, ok := token["logprob"]
		if !ok || value == nil {
			return nil, false
		}
		out = append(out, floatFromAny(value))
	}
	return out, true
}

func ExtractRoutingMatrices(choice map[string]any) ([]string, bool) {
	lpData, _ := choice["logprobs"].(map[string]any)
	if lpData == nil {
		return nil, false
	}
	content, _ := lpData["content"].([]any)
	if len(content) == 0 {
		return nil, false
	}
	out := make([]string, 0, len(content))
	anySet := false
	for _, item := range content {
		token, _ := item.(map[string]any)
		matrix := stringFromAny(token["routing_matrix"])
		if matrix != "" {
			anySet = true
		}
		out = append(out, matrix)
	}
	if !anySet {
		return nil, false
	}
	return out, true
}

func (s *DeploymentSampler) defaultCompletionRequest(ctx context.Context, prompt []int, opts CompletionRequestOptions) (map[string]any, ServerMetrics, error) {
	return s.StreamCompletions(ctx, prompt, opts)
}

func (s *DeploymentSampler) StreamCompletions(ctx context.Context, prompt []int, opts CompletionRequestOptions) (map[string]any, ServerMetrics, error) {
	payload := map[string]any{
		"model":                    s.Model,
		"prompt":                   prompt,
		"n":                        1,
		"max_tokens":               opts.MaxTokens,
		"temperature":              opts.Temperature,
		"stream":                   true,
		"perf_metrics_in_response": true,
	}
	payload["raw_output"] = false
	payload["return_token_ids"] = true
	if opts.Logprobs {
		payload["logprobs"] = true
	}
	if opts.Echo {
		payload["echo"] = true
	}
	if opts.IncludeRoutingMatrix {
		payload["include_routing_matrix"] = true
	}
	if len(opts.Stop) > 0 {
		payload["stop"] = opts.Stop
	}
	if opts.PromptCacheKey != "" {
		payload["prompt_cache_key"] = opts.PromptCacheKey
	}
	for key, value := range opts.Extra {
		payload[key] = value
	}
	if _, exists := payload["top_p"]; !exists {
		payload["top_p"] = 1.0
	}
	if _, exists := payload["top_k"]; !exists {
		payload["top_k"] = 0
	}
	if opts.RawOutput || payload["raw_output"] == true {
		return nil, ServerMetrics{}, fmt.Errorf("deployment sampler requires raw_output=false")
	}
	payload["return_token_ids"] = true
	headers, err := s.routingRequest(ctx, payload, opts)
	if err != nil {
		return nil, ServerMetrics{}, err
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return nil, ServerMetrics{}, err
	}
	var lastStatus int
	for hotloadAttempt := 0; hotloadAttempt <= SamplerHotloadMaxRetries; hotloadAttempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.InferenceURL+"/inference/v1/completions", bytes.NewReader(data))
		if err != nil {
			return nil, ServerMetrics{}, err
		}
		req.Header = headers.Clone()
		requestStarted := s.Now()
		resp, err := s.credentials.do(s.HTTPClient, req)
		if err != nil {
			return nil, ServerMetrics{}, err
		}
		lastStatus = resp.StatusCode
		if (resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusTooEarly) && hotloadAttempt < SamplerHotloadMaxRetries {
			resp.Body.Close()
			s.Sleep(SamplerHotloadRetryInterval)
			continue
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			body, readErr := io.ReadAll(resp.Body)
			resp.Body.Close()
			metrics := ServerMetricsFromHTTPHeaders(resp.Header)
			if readErr != nil {
				return nil, metrics, &CompletionResponseError{Err: readErr, StatusCode: resp.StatusCode, Headers: resp.Header.Clone()}
			}
			return nil, metrics, &CompletionHTTPStatusError{StatusCode: resp.StatusCode, Body: body, Headers: resp.Header.Clone()}
		}
		evidence := &completionBodyEvidence{reader: resp.Body}
		result, metrics, err := s.readStreamResponse(evidence, resp.Header, requestStarted, payload)
		resp.Body.Close()
		if err != nil {
			metrics = ServerMetricsFromHTTPHeaders(resp.Header)
			metrics.HTTPStatusCode = intPointer(resp.StatusCode)
			id := ""
			var upstream *UpstreamStreamError
			if errors.As(err, &upstream) {
				id = upstream.ResponseID
			}
			err = &CompletionResponseError{
				Err: err, StatusCode: resp.StatusCode, Headers: resp.Header.Clone(), UpstreamResponseID: id,
				SSEBody: evidence.prefix, SSEBodyTruncated: evidence.truncated || !evidence.complete,
			}
		}
		if err == nil {
			elapsed := s.Now().Sub(requestStarted).Seconds()
			metrics.ClientLatency = &elapsed
			if usage, ok := result["usage"].(map[string]any); ok {
				if n, ok := intFromStrictAny(usage["completion_tokens"]); ok {
					metrics.CompletionTokens = &n
				}
			}
		}
		return result, metrics, err
	}
	return nil, ServerMetrics{}, &CompletionHTTPStatusError{StatusCode: lastStatus}
}

const completionEvidenceLimit = 16 << 20

type completionBodyEvidence struct {
	reader    io.Reader
	prefix    []byte
	complete  bool
	truncated bool
}

func (e *completionBodyEvidence) Read(p []byte) (int, error) {
	n, err := e.reader.Read(p)
	copied := min(n, completionEvidenceLimit-len(e.prefix))
	e.prefix = append(e.prefix, p[:copied]...)
	e.truncated = e.truncated || copied < n
	e.complete = err == io.EOF
	return n, err
}

func (s *DeploymentSampler) assembleStreamResponse(body []byte, headers http.Header, requests ...map[string]any) (map[string]any, ServerMetrics, error) {
	return s.readStreamResponse(bytes.NewReader(body), headers, s.Now(), requests...)
}

func (s *DeploymentSampler) readStreamResponse(reader io.Reader, headers http.Header, started time.Time, requests ...map[string]any) (map[string]any, ServerMetrics, error) {
	events := newSSEEventReader(reader, NewSSEDecoder())
	var firstToken time.Time
	var accumulatedText strings.Builder
	var accumulatedLogprobs []any
	finishReason := ""
	var usageInfo any
	routingMetadata := map[string]any{}
	var tokenIDs []int
	var promptIDs []int
	missingIDs := false
	var perfMetrics map[string]string
	upstreamResponseID := ""
	hasSeenFinishReason := false

	for {
		event, err := events.next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, ServerMetrics{}, err
		}
		if event.Event == "error" {
			payload, _ := decodeStreamEvent(event.Data)
			if id, ok := payload["id"].(string); ok {
				upstreamResponseID = boundedCorrelation(id)
			}
			return nil, ServerMetrics{}, upstreamStreamError(payload, "", upstreamResponseID)
		}
		if strings.TrimSpace(event.Data) == "[DONE]" {
			if err := events.scanner.Err(); err != nil {
				return nil, ServerMetrics{}, err
			}
			if _, err := io.Copy(io.Discard, reader); err != nil {
				return nil, ServerMetrics{}, err
			}
			break
		}
		if strings.TrimSpace(event.Data) == "" {
			continue
		}
		chunk, err := decodeStreamEvent(event.Data)
		if err != nil {
			if event.Event == "ping" || event.Event == "heartbeat" || event.Event == "keepalive" {
				continue
			}
			return nil, ServerMetrics{}, err
		}
		if chunk["error"] != nil {
			return nil, ServerMetrics{}, upstreamStreamError(chunk, "", stringFromAny(chunk["id"]))
		}
		if value := chunk["usage"]; value != nil {
			if _, ok := value.(map[string]any); !ok {
				return nil, ServerMetrics{}, &SSEProtocolError{Message: "completion usage must be an object"}
			}
		}
		if value, exists := chunk["choices"]; exists {
			choices, ok := value.([]any)
			if !ok {
				return nil, ServerMetrics{}, &SSEProtocolError{Message: "completion choices must be a list of objects"}
			}
			for _, choice := range choices {
				if _, ok := choice.(map[string]any); !ok {
					return nil, ServerMetrics{}, &SSEProtocolError{Message: "completion choices must be a list of objects"}
				}
			}
		}
		if upstreamResponseID == "" {
			upstreamResponseID = boundedCorrelation(stringFromAny(chunk["id"]))
		}
		choices, _ := chunk["choices"].([]any)
		for _, item := range choices {
			choice, _ := item.(map[string]any)
			if choice == nil {
				continue
			}
			if idx, exists := choice["index"]; exists {
				n, ok := intFromStrictAny(idx)
				if !ok || n != 0 {
					return nil, ServerMetrics{}, &SSEProtocolError{Message: "streaming completions require n=1"}
				}
			}
			lp, _ := choice["logprobs"].(map[string]any)
			content, hasContent := lp["content"].([]any)
			if ids := choice["token_ids"]; ids != nil {
				decoded, ok := intSliceFromAny(ids)
				if !ok {
					return nil, ServerMetrics{}, &SSEProtocolError{Message: "completion token_ids must be a list of integers"}
				}
				if lp["content"] != nil {
					if !hasContent || len(content) != len(decoded) {
						return nil, ServerMetrics{}, &SSEProtocolError{Message: "completion token IDs and logprobs are not aligned"}
					}
					for i, row := range content {
						item, ok := row.(map[string]any)
						if !ok {
							return nil, ServerMetrics{}, &SSEProtocolError{Message: "invalid logprob row"}
						}
						if value := item["token_id"]; value != nil {
							n, ok := intFromStrictAny(value)
							if !ok || n != decoded[i] {
								return nil, ServerMetrics{}, &SSEProtocolError{Message: "completion token IDs disagree with logprob token IDs"}
							}
						}
					}
				}
				if tokenIDs == nil {
					tokenIDs = []int{}
				}
				tokenIDs = append(tokenIDs, decoded...)
			} else if stringFromAny(choice["text"]) != "" || len(content) > 0 {
				missingIDs = true
			}
			if ids := choice["prompt_token_ids"]; ids != nil {
				next, ok := intSliceFromAny(ids)
				if !ok || promptIDs != nil && !slices.Equal(promptIDs, next) {
					return nil, ServerMetrics{}, &SSEProtocolError{Message: "invalid or inconsistent server prompt IDs"}
				}
				promptIDs = append([]int{}, next...)
			}
			for _, key := range []string{"rollout_tokens_format", "rollout_tokens_references", "sample_extra_format", "sample_extra_references", "routing_matrix_format", "r3_store_id", "routing_references", "top_sampling_format", "top_sampling_references", "sampling_mask_format", "sampling_mask_references"} {
				if value, ok := choice[key]; ok {
					routingMetadata[key] = value
				}
			}
			if textDelta := stringFromAny(choice["text"]); textDelta != "" {
				if firstToken.IsZero() {
					firstToken = s.Now()
				}
				accumulatedText.WriteString(textDelta)
			}
			if lp, _ := choice["logprobs"].(map[string]any); lp != nil {
				if content, _ := lp["content"].([]any); len(content) > 0 {
					accumulatedLogprobs = append(accumulatedLogprobs, content...)
				}
			}
			if fr := stringFromAny(choice["finish_reason"]); fr != "" {
				if fr != "stop" && fr != "length" && fr != "tool_calls" {
					return nil, ServerMetrics{}, upstreamStreamError(nil, fr, upstreamResponseID)
				}
				finishReason = fr
				hasSeenFinishReason = true
			}
		}
		if usage, ok := chunk["usage"]; ok {
			usageInfo = usage
		}
		if perf, _ := chunk["perf_metrics"].(map[string]any); perf != nil {
			perfMetrics = stringMapFromAny(perf)
		}
	}
	if !hasSeenFinishReason {
		return nil, ServerMetrics{}, &SSETruncationError{Message: "Transient server-side error: the inference deployment closed the SSE stream without a successful finish_reason. The SDK is retrying. If this persists across all retry attempts, contact the Fireworks team."}
	}
	if missingIDs || tokenIDs == nil || promptIDs == nil {
		return nil, ServerMetrics{}, &SSEProtocolError{Message: "completion stream omitted token_ids or prompt_token_ids"}
	}
	if len(requests) > 0 {
		req := requests[0]
		if req["logprobs"] == true && len(tokenIDs) != len(accumulatedLogprobs) {
			return nil, ServerMetrics{}, &SSEProtocolError{Message: "completion token IDs and logprobs are not aligned"}
		}
		if usage, ok := usageInfo.(map[string]any); ok {
			if count, ok := intFromStrictAny(usage["completion_tokens"]); ok {
				echo := 0
				if req["echo"] == true {
					echo = len(promptIDs)
				}
				if n, ok := intFromStrictAny(req["echo_last"]); ok {
					echo = min(n, len(promptIDs))
				}
				if len(tokenIDs) != count+echo {
					return nil, ServerMetrics{}, &SSEProtocolError{Message: "completion token count disagrees with usage"}
				}
			}
		}
	}
	choice := map[string]any{
		"text":          accumulatedText.String(),
		"finish_reason": finishReason,
	}
	for key, value := range routingMetadata {
		choice[key] = value
	}
	if len(accumulatedLogprobs) > 0 {
		choice["logprobs"] = map[string]any{"content": accumulatedLogprobs}
	}
	if tokenIDs != nil {
		choice["token_ids"] = tokenIDs
	}
	choice["prompt_token_ids"] = promptIDs
	result := map[string]any{"choices": []any{choice}}
	if upstreamResponseID != "" {
		result["id"] = upstreamResponseID
	}
	if usageInfo != nil {
		result["usage"] = usageInfo
	}
	metricValues := make(map[string]string, len(headers)+len(perfMetrics))
	for key, value := range HTTPHeaderStringMap(headers) {
		metricValues[strings.ToLower(key)] = value
	}
	for key, value := range perfMetrics {
		metricValues[strings.ToLower(key)] = value
	}
	metrics := ServerMetricsFromHeaders(metricValues)
	if !firstToken.IsZero() {
		ttft := firstToken.Sub(started).Seconds()
		metrics.ClientTTFT = &ttft
	}
	status := http.StatusOK
	metrics.HTTPStatusCode = &status
	return result, metrics, nil
}

func ServerMetricsFromHeaders(headers map[string]string, clientTTFT ...float64) ServerMetrics {
	normalized := make(map[string]string, len(headers))
	for key, value := range headers {
		normalized[strings.ToLower(key)] = value
	}
	value := func(key string) string {
		if got := normalized[key]; got != "" {
			return got
		}
		return normalized["fireworks-"+key]
	}
	metrics := ServerMetrics{
		NumConcurrentRequests:   parseOptionalInt(value("num-concurrent-requests")),
		PrefillQueueDuration:    parseOptionalFloat(value("prefill-queue-duration")),
		GenerationQueueDuration: parseOptionalFloat(value("generation-queue-duration")),
		ServerTTFT:              parseOptionalFloat(value("server-time-to-first-token")),
		CachedPromptTokens:      parseOptionalInt(value("cached-prompt-tokens")),
		PromptTokens:            parseOptionalInt(value("prompt-tokens")),
		ServerProcessingTime:    parseOptionalFloat(value("server-processing-time")),
		TokenizerQueueDuration:  parseOptionalFloat(value("tokenizer-queue-duration")),
		TokenizerDuration:       parseOptionalFloat(value("tokenizer-duration")),
		PrefillDuration:         parseOptionalFloat(value("prefill-duration")),
		GenerationDuration:      parseOptionalFloat(value("generation-duration")),
		ResponseRequestID:       value("x-request-id"),
		BackendHost:             value("backend-host"),
		Deployment:              value("deployment"),
		PodTemplateHash:         value("pod-template-hash"),
	}
	if len(clientTTFT) > 0 {
		metrics.ClientTTFT = &clientTTFT[0]
	}
	return metrics
}

func ServerMetricsFromHTTPHeaders(headers http.Header, clientTTFT ...float64) ServerMetrics {
	return ServerMetricsFromHeaders(HTTPHeaderStringMap(headers), clientTTFT...)
}

func HTTPHeaderStringMap(headers http.Header) map[string]string {
	values := make(map[string]string, len(headers))
	for key := range headers {
		values[key] = headers.Get(key)
	}
	return values
}

func sampleOptions(opts ...SampleOptions) SampleOptions {
	opt := SampleOptions{
		N:           1,
		MaxTokens:   1024,
		Temperature: 1.0,
	}
	if len(opts) > 0 {
		provided := opts[0]
		if provided.N != 0 {
			opt.N = provided.N
		}
		if provided.MaxTokens != 0 {
			opt.MaxTokens = provided.MaxTokens
		}
		if provided.Temperature != 0 {
			opt.Temperature = provided.Temperature
		}
		opt.MaxSeqLen = provided.MaxSeqLen
		opt.Logprobs = provided.Logprobs
		opt.Echo = provided.Echo
		opt.IncludeRolloutTokens = provided.IncludeRolloutTokens
		opt.IncludeRoutingMatrix = provided.IncludeRoutingMatrix
		opt.R3TTLSeconds = provided.R3TTLSeconds
		opt.Stop = provided.Stop
		opt.Extra = cloneAnyMap(provided.Extra)
		opt.TimeoutDiagnosticContext = provided.TimeoutDiagnosticContext
		opt.SamplingContext = cloneAnyMap(provided.SamplingContext)
		opt.PromptCacheKey = provided.PromptCacheKey
		opt.AdditionalHeaders = cloneStringMap(provided.AdditionalHeaders)
		opt.LogicalRequestID = provided.LogicalRequestID
	}
	return opt
}

func (s *DeploymentSampler) resolveStop(stop any) ([]string, error) {
	switch values := stop.(type) {
	case nil:
		return nil, nil
	case []string:
		return append([]string(nil), values...), nil
	case []int:
		if s.Tokenizer == nil {
			return nil, fmt.Errorf("tokenizer is required to convert integer stop token IDs to string stop sequences for the completions API")
		}
		out := make([]string, 0, len(values))
		for _, tokenID := range values {
			text, err := s.Tokenizer.Decode([]int{tokenID})
			if err != nil {
				return nil, err
			}
			out = append(out, text)
		}
		return out, nil
	case []any:
		if len(values) == 0 {
			return nil, nil
		}
		allString := true
		allInt := true
		for _, value := range values {
			if _, ok := value.(string); !ok {
				allString = false
			}
			if _, ok := intFromStrictAny(value); !ok {
				allInt = false
			}
		}
		if allString {
			out := make([]string, 0, len(values))
			for _, value := range values {
				out = append(out, value.(string))
			}
			return out, nil
		}
		if allInt {
			ints := make([]int, 0, len(values))
			for _, value := range values {
				got, _ := intFromStrictAny(value)
				ints = append(ints, got)
			}
			return s.resolveStop(ints)
		}
	}
	return nil, fmt.Errorf("stop must be []string or []int")
}

func intSliceFromAny(value any) ([]int, bool) {
	switch values := value.(type) {
	case []int:
		return append([]int(nil), values...), true
	case []int64:
		out := make([]int, len(values))
		for i, value := range values {
			out[i] = int(value)
		}
		return out, true
	case []float64:
		out := make([]int, len(values))
		for i, value := range values {
			out[i] = int(value)
		}
		return out, true
	case []any:
		out := make([]int, 0, len(values))
		for _, value := range values {
			got, ok := intFromStrictAny(value)
			if !ok {
				return nil, false
			}
			out = append(out, got)
		}
		return out, true
	default:
		return nil, false
	}
}

func intFromStrictAny(value any) (int, bool) {
	switch v := value.(type) {
	case int:
		return v, true
	case int64:
		return int(v), true
	case float64:
		if math.IsNaN(v) || math.IsInf(v, 0) || v != math.Trunc(v) || v >= float64(int(^uint(0)>>1)) || v < float64(-int(^uint(0)>>1)-1) {
			return 0, false
		}
		return int(v), true
	case json.Number:
		i, err := v.Int64()
		if err == nil {
			return int(i), true
		}
		f, err := strconv.ParseFloat(string(v), 64)
		if err != nil {
			return 0, false
		}
		return intFromStrictAny(f)
	default:
		return 0, false
	}
}

func floatFromAny(value any) float64 {
	switch v := value.(type) {
	case float64:
		return v
	case float32:
		return float64(v)
	case int:
		return float64(v)
	case int64:
		return float64(v)
	case json.Number:
		out, _ := strconv.ParseFloat(string(v), 64)
		return out
	default:
		return 0
	}
}

func intSlicePrefixEqual(values, prefix []int) bool {
	if len(values) < len(prefix) {
		return false
	}
	for i := range prefix {
		if values[i] != prefix[i] {
			return false
		}
	}
	return true
}

func mapKeys(values map[string]any) []string {
	keys := make([]string, 0, len(values))
	for key := range values {
		keys = append(keys, key)
	}
	return keys
}

func samplerRetryableCompletionError(err error) bool {
	var upstream *UpstreamStreamError
	if errors.As(err, &upstream) {
		return samplerRetryHTTPTransientCodes[upstream.Status]
	}
	if errors.Is(err, context.Canceled) {
		return false
	}
	var trunc *SSETruncationError
	if errors.As(err, &trunc) {
		return true
	}
	var statusErr *CompletionHTTPStatusError
	if errors.As(err, &statusErr) {
		return samplerRetryHTTPTransientCodes[statusErr.StatusCode]
	}
	var netErr net.Error
	if errors.As(err, &netErr) {
		return true
	}
	return false
}

func stringMapFromAny(values map[string]any) map[string]string {
	out := make(map[string]string, len(values))
	for key, value := range values {
		switch v := value.(type) {
		case string:
			out[key] = v
		case fmt.Stringer:
			out[key] = v.String()
		default:
			out[key] = fmt.Sprint(v)
		}
	}
	return out
}

func firetitanStopReason(finishReason string) string {
	if finishReason == "length" {
		return "length"
	}
	return "stop"
}

type FixedConcurrencyController struct {
	maxConcurrency int
	sem            chan struct{}
}

func NewFixedConcurrencyController(maxConcurrency int) *FixedConcurrencyController {
	if maxConcurrency <= 0 {
		maxConcurrency = 1
	}
	sem := make(chan struct{}, maxConcurrency)
	for i := 0; i < maxConcurrency; i++ {
		sem <- struct{}{}
	}
	return &FixedConcurrencyController{
		maxConcurrency: maxConcurrency,
		sem:            sem,
	}
}

func (c *FixedConcurrencyController) WindowSize() int {
	return c.maxConcurrency
}

func (c *FixedConcurrencyController) Acquire(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	select {
	case <-c.sem:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (c *FixedConcurrencyController) Release(_ *ServerMetrics) {
	select {
	case c.sem <- struct{}{}:
	default:
	}
}

func (c *FixedConcurrencyController) StepCompleted() map[string]float64 {
	return map[string]float64{"window": float64(c.maxConcurrency)}
}

type AdaptiveConcurrencyOptions struct {
	InitialWindow          int
	MinWindow              int
	MaxWindow              int
	PrefillQueueTarget     float64
	AdditiveIncrease       float64
	MultiplicativeDecrease float64
	EMAAlpha               float64
	AdjustmentInterval     *int
	ShrinkCooldown         *time.Duration
}

type AdaptiveConcurrencyController struct {
	mu                     sync.Mutex
	window                 float64
	minWindow              int
	maxWindow              int
	prefillQueueTarget     float64
	additiveIncrease       float64
	multiplicativeDecrease float64
	emaAlpha               float64
	adjustmentInterval     int
	intervalRequests       int
	emaPrefillQueue        *float64
	sem                    chan struct{}
	shrinkCooldown         time.Duration
	lastShrinkAt           time.Time
	pendingDecrease        int
	inFlight               int

	completedRequests       int
	stepPrefillQueues       []float64
	ignoreStartedBefore     time.Time
	stalePrefill            int
	stepMetricsCount        int
	stepCacheHits           int
	stepCacheTotal          int
	intervalStatusResponses int
	intervalCongested       int
	stepStatusResponses     int
	stepCongested           int
	stepCongestionEvents    int
	stepRetryExhaustions    int
	stepWindowSum           float64
	stepWindowSamples       int
	stepMaxInFlight         int
}

func NewAdaptiveConcurrencyController(opts ...AdaptiveConcurrencyOptions) *AdaptiveConcurrencyController {
	opt := AdaptiveConcurrencyOptions{
		InitialWindow:          8,
		MinWindow:              1,
		MaxWindow:              256,
		PrefillQueueTarget:     0.5,
		AdditiveIncrease:       1.0,
		MultiplicativeDecrease: 0.5,
		EMAAlpha:               0.3,
	}
	defaultAdjustmentInterval := 32
	defaultShrinkCooldown := time.Second
	opt.AdjustmentInterval = &defaultAdjustmentInterval
	opt.ShrinkCooldown = &defaultShrinkCooldown
	if len(opts) > 0 {
		provided := opts[0]
		if provided.InitialWindow != 0 {
			opt.InitialWindow = provided.InitialWindow
		}
		if provided.MinWindow != 0 {
			opt.MinWindow = provided.MinWindow
		}
		if provided.MaxWindow != 0 {
			opt.MaxWindow = provided.MaxWindow
		}
		if provided.PrefillQueueTarget != 0 {
			opt.PrefillQueueTarget = provided.PrefillQueueTarget
		}
		if provided.AdditiveIncrease != 0 {
			opt.AdditiveIncrease = provided.AdditiveIncrease
		}
		if provided.MultiplicativeDecrease != 0 {
			opt.MultiplicativeDecrease = provided.MultiplicativeDecrease
		}
		if provided.EMAAlpha != 0 {
			opt.EMAAlpha = provided.EMAAlpha
		}
		if provided.AdjustmentInterval != nil {
			opt.AdjustmentInterval = provided.AdjustmentInterval
		}
		if provided.ShrinkCooldown != nil {
			opt.ShrinkCooldown = provided.ShrinkCooldown
		}
	}
	if *opt.AdjustmentInterval < 0 {
		zero := 0
		opt.AdjustmentInterval = &zero
	}
	if opt.InitialWindow < opt.MinWindow {
		opt.InitialWindow = opt.MinWindow
	}
	if opt.InitialWindow > opt.MaxWindow {
		opt.InitialWindow = opt.MaxWindow
	}
	sem := make(chan struct{}, opt.MaxWindow)
	for i := 0; i < opt.InitialWindow; i++ {
		sem <- struct{}{}
	}
	return &AdaptiveConcurrencyController{
		window:                 float64(opt.InitialWindow),
		minWindow:              opt.MinWindow,
		maxWindow:              opt.MaxWindow,
		prefillQueueTarget:     opt.PrefillQueueTarget,
		additiveIncrease:       opt.AdditiveIncrease,
		multiplicativeDecrease: opt.MultiplicativeDecrease,
		emaAlpha:               opt.EMAAlpha,
		adjustmentInterval:     *opt.AdjustmentInterval,
		sem:                    sem,
		shrinkCooldown:         *opt.ShrinkCooldown,
	}
}

func (c *AdaptiveConcurrencyController) WindowSize() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.windowSizeLocked()
}

func (c *AdaptiveConcurrencyController) EMAPrefillQueue() *float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.emaPrefillQueue == nil {
		return nil
	}
	value := *c.emaPrefillQueue
	return &value
}

func (c *AdaptiveConcurrencyController) Acquire(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	select {
	case <-c.sem:
		c.mu.Lock()
		c.inFlight++
		if c.inFlight > c.stepMaxInFlight {
			c.stepMaxInFlight = c.inFlight
		}
		c.mu.Unlock()
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (c *AdaptiveConcurrencyController) Release(metrics *ServerMetrics) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.inFlight > 0 {
		c.inFlight--
	}
	c.completedRequests++
	c.stepWindowSum += float64(c.windowSizeLocked())
	c.stepWindowSamples++
	stale := false
	if metrics != nil {
		if metrics.PrefillQueueDuration != nil {
			stale = !metrics.ClientRequestStartedAt.IsZero() && metrics.ClientRequestStartedAt.Before(c.ignoreStartedBefore)
			if stale {
				c.stalePrefill++
			} else {
				c.stepPrefillQueues = append(c.stepPrefillQueues, *metrics.PrefillQueueDuration)
			}
		} else if metrics.HTTPStatusCode != nil || metrics.TransportError {
			status := 0
			if metrics.HTTPStatusCode != nil {
				status = *metrics.HTTPStatusCode
			}
			congested := metrics.TransportError || status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable
			if congested || (status >= 200 && status < 300) {
				c.intervalStatusResponses++
				c.stepStatusResponses++
			}
			if congested {
				c.intervalCongested++
				c.stepCongested++
				now := time.Now()
				if c.lastShrinkAt.IsZero() || now.Sub(c.lastShrinkAt) >= c.shrinkCooldown {
					factor := c.multiplicativeDecrease
					if metrics.RetryAttempt != nil && *metrics.RetryAttempt >= 3 {
						factor *= c.multiplicativeDecrease
					}
					c.resizeWindowLocked(c.window * factor)
					c.lastShrinkAt = now
					c.stepCongestionEvents++
				}
			}
		}
		c.stepMetricsCount++
		if metrics.CachedPromptTokens != nil {
			c.stepCacheHits += *metrics.CachedPromptTokens
		}
		if metrics.PromptTokens != nil {
			c.stepCacheTotal += *metrics.PromptTokens
		}
	}
	if c.adjustmentInterval > 0 && !stale {
		c.intervalRequests++
		ready := c.intervalRequests >= c.adjustmentInterval
		if len(c.stepPrefillQueues) > 0 {
			ready = len(c.stepPrefillQueues) >= min(c.adjustmentInterval, c.windowSizeLocked())
		}
		if ready {
			if len(c.stepPrefillQueues) > 0 {
				c.updateWindowLocked(averageFloat64(c.stepPrefillQueues))
			} else if c.intervalStatusResponses > 0 && c.intervalCongested == 0 {
				c.resizeWindowLocked(c.window + c.additiveIncrease)
			}
			c.stepPrefillQueues = nil
			c.intervalStatusResponses = 0
			c.intervalCongested = 0
			c.intervalRequests = 0
		}
	}
	if c.pendingDecrease > 0 {
		c.pendingDecrease--
	} else {
		select {
		case c.sem <- struct{}{}:
		default:
		}
	}
}

func (c *AdaptiveConcurrencyController) NoteRetryExhausted(metrics *ServerMetrics) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if metrics == nil || metrics.PrefillQueueDuration != nil {
		return
	}
	status := 0
	if metrics.HTTPStatusCode != nil {
		status = *metrics.HTTPStatusCode
	}
	if metrics.TransportError || status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable {
		c.stepRetryExhaustions++
	}
}

func (c *AdaptiveConcurrencyController) StepCompleted() map[string]float64 {
	c.mu.Lock()
	defer c.mu.Unlock()

	summary := map[string]float64{
		"window":                     float64(c.windowSizeLocked()),
		"requests":                   float64(c.stepMetricsCount),
		"stale_prefill_observations": float64(c.stalePrefill),
	}
	if len(c.stepPrefillQueues) > 0 {
		avgPQ := averageFloat64(c.stepPrefillQueues)
		summary["avg_pq"] = avgPQ
		c.updateWindowLocked(avgPQ)
		summary["window_after"] = float64(c.windowSizeLocked())
	} else if c.intervalStatusResponses > 0 && c.intervalCongested == 0 {
		c.resizeWindowLocked(c.window + c.additiveIncrease)
		summary["window_after"] = float64(c.windowSizeLocked())
	}
	if c.stepStatusResponses > 0 {
		summary["status_responses"] = float64(c.stepStatusResponses)
		summary["congestion_responses"] = float64(c.stepCongested)
		summary["congestion_rate"] = float64(c.stepCongested) / float64(c.stepStatusResponses)
	}
	if c.stepCongestionEvents > 0 {
		summary["congestion_events"] = float64(c.stepCongestionEvents)
	}
	if c.stepRetryExhaustions > 0 {
		summary["retry_exhaustions"] = float64(c.stepRetryExhaustions)
	}
	if c.pendingDecrease > 0 {
		summary["pending_decrease"] = float64(c.pendingDecrease)
	}
	if c.stepWindowSamples > 0 {
		summary["avg_window"] = c.stepWindowSum / float64(c.stepWindowSamples)
	}
	summary["max_in_flight"] = float64(c.stepMaxInFlight)
	if c.stepCacheTotal > 0 {
		summary["cache_hit_rate"] = float64(c.stepCacheHits) / float64(c.stepCacheTotal)
	}
	if c.emaPrefillQueue != nil {
		summary["ema_pq"] = *c.emaPrefillQueue
	}

	c.stepPrefillQueues = nil
	c.intervalRequests = 0
	c.stepMetricsCount = 0
	c.stalePrefill = 0
	c.stepCacheHits = 0
	c.stepCacheTotal = 0
	c.intervalStatusResponses = 0
	c.intervalCongested = 0
	c.stepStatusResponses = 0
	c.stepCongested = 0
	c.stepCongestionEvents = 0
	c.stepRetryExhaustions = 0
	c.stepWindowSum = 0
	c.stepWindowSamples = 0
	c.stepMaxInFlight = 0
	return summary
}

func (c *AdaptiveConcurrencyController) updateWindowLocked(avgPrefillQueue float64) {
	if c.emaPrefillQueue == nil || (*c.emaPrefillQueue > c.prefillQueueTarget && avgPrefillQueue <= c.prefillQueueTarget) {
		value := avgPrefillQueue
		c.emaPrefillQueue = &value
	} else {
		value := c.emaAlpha*avgPrefillQueue + (1-c.emaAlpha)*(*c.emaPrefillQueue)
		c.emaPrefillQueue = &value
	}

	proposed := c.window
	if *c.emaPrefillQueue > c.prefillQueueTarget {
		proposed *= c.multiplicativeDecrease
	} else {
		headroom := c.prefillQueueTarget / maxFloat64(*c.emaPrefillQueue, 0.001)
		increase := c.additiveIncrease * minFloat64(headroom, 4.0)
		proposed += increase
	}
	c.resizeWindowLocked(proposed)
}

func (c *AdaptiveConcurrencyController) resizeWindowLocked(proposed float64) {
	if proposed < c.window {
		c.ignoreStartedBefore = time.Now()
		c.stepPrefillQueues = nil
	}
	oldWindow := c.windowSizeLocked()
	c.window = maxFloat64(float64(c.minWindow), minFloat64(float64(c.maxWindow), proposed))
	newWindow := c.windowSizeLocked()
	c.resizeSemaphoreLocked(oldWindow, newWindow)
}

func (c *AdaptiveConcurrencyController) windowSizeLocked() int {
	return maxInt(c.minWindow, minInt(c.maxWindow, int(c.window)))
}

func (c *AdaptiveConcurrencyController) resizeSemaphoreLocked(oldSize, newSize int) {
	delta := newSize - oldSize
	if delta > 0 {
		if c.pendingDecrease > 0 {
			paid := minInt(delta, c.pendingDecrease)
			c.pendingDecrease -= paid
			delta -= paid
		}
		for i := 0; i < delta; i++ {
			select {
			case c.sem <- struct{}{}:
			default:
			}
		}
		return
	}
	for i := 0; i < -delta; i++ {
		select {
		case <-c.sem:
		default:
			c.pendingDecrease++
		}
	}
}

func parseOptionalInt(raw string) *int {
	if raw == "" {
		return nil
	}
	value, err := strconv.Atoi(raw)
	if err != nil {
		return nil
	}
	return &value
}

func parseOptionalFloat(raw string) *float64 {
	if raw == "" {
		return nil
	}
	value, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return nil
	}
	return &value
}

func averageFloat64(values []float64) float64 {
	total := 0.0
	for _, value := range values {
		total += value
	}
	return total / float64(len(values))
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func minFloat64(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}

func maxFloat64(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}

func optionalLength[T any](values []T) int {
	if values == nil {
		return -1
	}
	return len(values)
}
func ExtractTopLogprobs(choice map[string]any) ([][]int, [][]float64) {
	lp, _ := choice["logprobs"].(map[string]any)
	content, _ := lp["content"].([]any)
	if len(content) == 0 {
		return nil, nil
	}
	ids := make([][]int, 0, len(content))
	values := make([][]float64, 0, len(content))
	for _, entry := range content {
		token, _ := entry.(map[string]any)
		candidates, _ := token["top_logprobs"].([]any)
		if len(candidates) == 0 {
			return nil, nil
		}
		var rowIDs []int
		var rowValues []float64
		for _, candidate := range candidates {
			c, _ := candidate.(map[string]any)
			id, ok := intFromStrictAny(c["token_id"])
			if !ok || c["logprob"] == nil {
				return nil, nil
			}
			switch c["logprob"].(type) {
			case float64, float32, int, int64:
			default:
				return nil, nil
			}
			rowIDs = append(rowIDs, id)
			rowValues = append(rowValues, floatFromAny(c["logprob"]))
		}
		ids = append(ids, rowIDs)
		values = append(values, rowValues)
	}
	return ids, values
}
func (v FiretitanSampledSequence) MarshalJSON() ([]byte, error) {
	type wire FiretitanSampledSequence
	if v.RoutingMatrices != nil {
		return nil, fmt.Errorf("inline routing matrices are unsupported")
	}
	if v.RoutingReferences == nil {
		return json.Marshal(wire(v))
	}
	return json.Marshal(struct {
		wire
		Routing any `json:"routing_matrices"`
	}{wire(v), v.RoutingReferences})
}

func (v *FiretitanSampledSequence) UnmarshalJSON(data []byte) error {
	type wire FiretitanSampledSequence
	var decoded struct {
		wire
		Routing json.RawMessage `json:"routing_matrices"`
	}
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	*v = FiretitanSampledSequence(decoded.wire)
	inline, refs, err := RoutingFromWire(decoded.Routing)
	if err != nil {
		return err
	}
	if inline != nil {
		return fmt.Errorf("inline routing matrices are unsupported")
	}
	v.RoutingReferences = refs
	return nil
}
