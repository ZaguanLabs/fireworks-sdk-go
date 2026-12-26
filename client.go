package fireworks

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"net/textproto"
	"net/url"
	"os"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	defaultBaseURL = "https://api.fireworks.ai"

	DefaultTimeout                   = time.Minute
	DefaultConnectTimeout            = 5 * time.Second
	DefaultMaxRetries                = 2
	DefaultMaxConnectionsPerHost     = 1000
	DefaultMaxIdleConnectionsPerHost = 20

	defaultTimeout      = DefaultTimeout
	defaultConnectLimit = DefaultConnectTimeout
	defaultMaxRetries   = DefaultMaxRetries
	initialRetryDelay   = 500 * time.Millisecond
	maxRetryDelay       = 8 * time.Second
)

type Client struct {
	workloadIdentity  *workloadIdentityAuth
	apiKey            string
	accountID         string
	baseURL           *url.URL
	baseURLOverridden bool
	httpClient        *http.Client
	httpClientOwned   bool
	defaultHeaders    http.Header
	defaultQuery      url.Values
	timeout           time.Duration
	maxRetries        int
	lifecycle         *clientLifecycle

	WatermarkDetections          *WatermarkDetectionsResource
	Chat                         *ChatResource
	Completions                  *CompletionsResource
	Messages                     *MessagesResource
	BatchInferenceJobs           *BatchInferenceJobsResource
	Deployments                  *DeploymentsResource
	Models                       *ModelsResource
	Lora                         *LoraResource
	DeploymentShapes             *DeploymentShapesResource
	DeploymentShapeVersions      *DeploymentShapeVersionsResource
	Datasets                     *DatasetsResource
	SupervisedFineTuningJobs     *SupervisedFineTuningJobsResource
	ReinforcementFineTuningJobs  *ReinforcementFineTuningJobsResource
	ReinforcementFineTuningSteps *ReinforcementFineTuningStepsResource
	DPOJobs                      *DPOJobsResource
	EvaluationJobs               *EvaluationJobsResource
	Evaluators                   *EvaluatorsResource
	Accounts                     *AccountsResource
	Users                        *UsersResource
	APIKeys                      *APIKeysResource
	Secrets                      *SecretsResource
}

type Fireworks = Client

type clientLifecycle struct {
	mu     sync.RWMutex
	closed bool
}

type ClientOption func(*clientConfig)

type clientConfig struct {
	tokenExchangeURL    string
	apiKeySet           bool
	workloadIdentitySet bool
	workloadIdentity    *WorkloadIdentity
	apiKey              string
	accountID           string
	baseURL             string
	baseURLSet          bool
	httpClient          *http.Client
	httpClientOwned     bool
	defaultHeaders      http.Header
	defaultHeadersAdd   bool
	defaultHeadersSet   bool
	defaultQuery        url.Values
	defaultQueryAdd     bool
	defaultQuerySet     bool
	timeout             time.Duration
	timeoutSet          bool
	maxRetries          int
}

func WithAPIKey(apiKey string) ClientOption {
	return func(c *clientConfig) {
		c.apiKey = apiKey
		c.apiKeySet = true
	}
}

func WithDefaultAccountID(accountID string) ClientOption {
	return func(c *clientConfig) {
		c.accountID = accountID
	}
}

func WithBaseURL(baseURL string) ClientOption {
	return func(c *clientConfig) {
		c.baseURL = baseURL
		c.baseURLSet = true
	}
}

func WithHTTPClient(httpClient *http.Client) ClientOption {
	return func(c *clientConfig) {
		c.httpClient = httpClient
		c.httpClientOwned = false
	}
}

func WithDefaultTimeout(timeout time.Duration) ClientOption {
	return func(c *clientConfig) {
		c.timeout = timeout
		c.timeoutSet = true
	}
}

func WithDefaultHeader(key, value string) ClientOption {
	return func(c *clientConfig) {
		c.defaultHeadersAdd = true
		if c.defaultHeaders == nil {
			c.defaultHeaders = make(http.Header)
		}
		c.defaultHeaders.Set(key, value)
	}
}

func WithDefaultOmitHeader(key string) ClientOption {
	return func(c *clientConfig) {
		c.defaultHeadersAdd = true
		if c.defaultHeaders == nil {
			c.defaultHeaders = make(http.Header)
		}
		c.defaultHeaders[key] = nil
	}
}

func WithDefaultHeaders(headers map[string]string) ClientOption {
	return func(c *clientConfig) {
		c.defaultHeadersAdd = true
		if c.defaultHeaders == nil {
			c.defaultHeaders = make(http.Header)
		}
		for key, value := range headers {
			c.defaultHeaders.Set(key, value)
		}
	}
}

func WithSetDefaultHeaders(headers map[string]string) ClientOption {
	return func(c *clientConfig) {
		c.defaultHeaders = make(http.Header)
		c.defaultHeadersSet = true
		for key, value := range headers {
			c.defaultHeaders.Set(key, value)
		}
	}
}

func WithDefaultQuery(query map[string]any) ClientOption {
	return func(c *clientConfig) {
		c.defaultQueryAdd = true
		if c.defaultQuery == nil {
			c.defaultQuery = make(url.Values)
		}
		for key, value := range query {
			addQueryValue(c.defaultQuery, key, value)
		}
	}
}

func WithSetDefaultQuery(query map[string]any) ClientOption {
	return func(c *clientConfig) {
		c.defaultQuery = make(url.Values)
		c.defaultQuerySet = true
		for key, value := range query {
			addQueryValue(c.defaultQuery, key, value)
		}
	}
}

func WithMaxRetries(maxRetries int) ClientOption {
	return func(c *clientConfig) {
		c.maxRetries = maxRetries
	}
}

func NewClient(opts ...ClientOption) (*Client, error) {
	cfg := clientConfig{maxRetries: defaultMaxRetries, timeout: defaultTimeout}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if cfg.tokenExchangeURL != "" && cfg.workloadIdentity != nil {
		id := *cfg.workloadIdentity
		id.TokenExchangeURL = cfg.tokenExchangeURL
		cfg.workloadIdentity = &id
	}
	if err := validateDefaultOptionModes(cfg); err != nil {
		return nil, err
	}

	if cfg.apiKey == "" && cfg.workloadIdentity == nil {
		cfg.apiKey = os.Getenv("FIREWORKS_API_KEY")
	}
	if cfg.apiKey == "" && cfg.workloadIdentity == nil {
		return nil, &Error{Message: "the api_key client option must be set either by passing WithAPIKey to NewClient or by setting the FIREWORKS_API_KEY environment variable"}
	}

	if cfg.accountID == "" {
		cfg.accountID = os.Getenv("FIREWORKS_ACCOUNT_ID")
	}

	baseURLOverridden := cfg.baseURLSet && cfg.baseURL != ""
	if cfg.baseURL == "" {
		cfg.baseURL = os.Getenv("FIREWORKS_BASE_URL")
		baseURLOverridden = cfg.baseURL != ""
	}
	if cfg.baseURL == "" {
		cfg.baseURL = defaultBaseURL
	}
	if cfg.timeout < 0 {
		cfg.timeout = defaultTimeout
	}

	parsedBaseURL, err := url.Parse(cfg.baseURL)
	if err != nil {
		return nil, fmt.Errorf("fireworks: invalid base URL: %w", err)
	}

	headers := make(http.Header)
	if !cfg.defaultHeadersSet {
		for key, values := range parseCustomHeadersEnv(os.Getenv("FIREWORKS_CUSTOM_HEADERS")) {
			for _, value := range values {
				headers.Add(key, value)
			}
		}
	}
	for key, values := range cfg.defaultHeaders {
		headers.Del(key)
		if values == nil {
			headers[key] = nil
			continue
		}
		for _, value := range values {
			headers.Add(key, value)
		}
	}

	httpClient := cfg.httpClient
	if httpClient == nil {
		httpClient = defaultHTTPClientWithTimeout(cfg.timeout)
		cfg.httpClientOwned = true
	}

	auth, err := newWorkloadIdentityAuth(cfg.workloadIdentity, cfg.apiKey, parsedBaseURL, httpClient, cfg.accountID)
	if err != nil {
		return nil, err
	}
	c := &Client{
		workloadIdentity:  auth,
		apiKey:            cfg.apiKey,
		accountID:         cfg.accountID,
		baseURL:           parsedBaseURL,
		baseURLOverridden: baseURLOverridden,
		httpClient:        httpClient,
		httpClientOwned:   cfg.httpClientOwned,
		defaultHeaders:    headers,
		defaultQuery:      cloneValues(cfg.defaultQuery),
		timeout:           cfg.timeout,
		maxRetries:        cfg.maxRetries,
		lifecycle:         &clientLifecycle{},
	}
	c.initResources()
	return c, nil
}

func MustNewClient(opts ...ClientOption) *Client {
	client, err := NewClient(opts...)
	if err != nil {
		panic(err)
	}
	return client
}

func (c *Client) WithOptions(opts ...ClientOption) (*Client, error) {
	cfg := clientConfig{
		apiKey:          c.apiKey,
		accountID:       c.accountID,
		baseURL:         c.baseURL.String(),
		baseURLSet:      c.baseURLOverridden,
		httpClient:      c.httpClient,
		httpClientOwned: c.httpClientOwned,
		defaultHeaders:  c.defaultHeaders.Clone(),
		defaultQuery:    cloneValues(c.defaultQuery),
		timeout:         c.timeout,
		maxRetries:      c.maxRetries,
	}
	if c.workloadIdentity != nil {
		cfg.workloadIdentity = &c.workloadIdentity.source
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if cfg.apiKeySet && !cfg.workloadIdentitySet {
		cfg.workloadIdentity = nil
	}
	if cfg.workloadIdentitySet && !cfg.apiKeySet {
		cfg.apiKey = ""
	}
	if cfg.tokenExchangeURL != "" && cfg.workloadIdentity != nil {
		id := *cfg.workloadIdentity
		id.TokenExchangeURL = cfg.tokenExchangeURL
		cfg.workloadIdentity = &id
	}
	if err := validateDefaultOptionModes(cfg); err != nil {
		return nil, err
	}
	if cfg.apiKey == "" && cfg.workloadIdentity == nil {
		return nil, &Error{Message: "the api_key client option must be set either by passing WithAPIKey to NewClient or by setting the FIREWORKS_API_KEY environment variable"}
	}
	if cfg.baseURL == "" {
		cfg.baseURL = defaultBaseURL
		cfg.baseURLSet = false
	}
	if cfg.timeout < 0 {
		cfg.timeout = defaultTimeout
	}
	if cfg.httpClient == nil {
		cfg.httpClient = defaultHTTPClientWithTimeout(cfg.timeout)
		cfg.httpClientOwned = true
	} else if cfg.timeoutSet && cfg.httpClientOwned {
		cfg.httpClient = defaultHTTPClientWithTimeout(cfg.timeout)
	}
	lifecycle := c.lifecycle
	if cfg.httpClient != c.httpClient || lifecycle == nil {
		lifecycle = &clientLifecycle{}
	}

	parsedBaseURL, err := url.Parse(cfg.baseURL)
	if err != nil {
		return nil, fmt.Errorf("fireworks: invalid base URL: %w", err)
	}

	auth := c.workloadIdentity
	if auth == nil || cfg.workloadIdentity != &auth.source || cfg.accountID != c.accountID || cfg.baseURL != c.baseURL.String() || cfg.httpClient != c.httpClient || cfg.apiKey != "" {
		auth, err = newWorkloadIdentityAuth(cfg.workloadIdentity, cfg.apiKey, parsedBaseURL, cfg.httpClient, cfg.accountID)
		if err != nil {
			return nil, err
		}
	}

	clone := &Client{
		workloadIdentity:  auth,
		apiKey:            cfg.apiKey,
		accountID:         cfg.accountID,
		baseURL:           parsedBaseURL,
		baseURLOverridden: cfg.baseURLSet && cfg.baseURL != "",
		httpClient:        cfg.httpClient,
		httpClientOwned:   cfg.httpClientOwned,
		defaultHeaders:    cfg.defaultHeaders.Clone(),
		defaultQuery:      cloneValues(cfg.defaultQuery),
		timeout:           cfg.timeout,
		maxRetries:        cfg.maxRetries,
		lifecycle:         lifecycle,
	}
	clone.initResources()
	return clone, nil
}

func (c *Client) MustWithOptions(opts ...ClientOption) *Client {
	client, err := c.WithOptions(opts...)
	if err != nil {
		panic(err)
	}
	return client
}

func validateDefaultOptionModes(cfg clientConfig) error {
	if cfg.defaultHeadersSet && cfg.defaultHeadersAdd {
		return &Error{Message: "`default_headers` and `set_default_headers` arguments are mutually exclusive"}
	}
	if cfg.defaultQuerySet && cfg.defaultQueryAdd {
		return &Error{Message: "`default_query` and `set_default_query` arguments are mutually exclusive"}
	}
	return nil
}

func (c *Client) APIKey() string {
	return c.apiKey
}

func (c *Client) AccountID() string {
	return c.accountID
}

func (c *Client) BaseURL() string {
	base := *c.baseURL
	if base.Path == "" {
		base.Path = "/"
	} else if !strings.HasSuffix(base.Path, "/") {
		base.Path += "/"
		base.RawPath = ""
	}
	return base.String()
}

func (c *Client) MaxRetries() int {
	return c.maxRetries
}

func (c *Client) Timeout() time.Duration {
	return c.timeout
}

func (c *Client) IsClosed() bool {
	if c == nil || c.lifecycle == nil {
		return true
	}
	c.lifecycle.mu.RLock()
	defer c.lifecycle.mu.RUnlock()
	return c.lifecycle.closed
}

func (c *Client) Close() error {
	if c == nil {
		return nil
	}
	if c.lifecycle == nil {
		c.lifecycle = &clientLifecycle{}
	}
	c.lifecycle.mu.Lock()
	alreadyClosed := c.lifecycle.closed
	c.lifecycle.closed = true
	c.lifecycle.mu.Unlock()
	if !alreadyClosed && c.httpClient != nil {
		c.httpClient.CloseIdleConnections()
	}
	return nil
}

func (c *Client) closedError() error {
	if c.IsClosed() {
		return &Error{Message: "fireworks: client is closed"}
	}
	return nil
}

func (c *Client) initResources() {
	c.Chat = &ChatResource{client: c}
	c.Chat.Completions = &ChatCompletionsResource{client: c}
	c.Completions = &CompletionsResource{client: c}
	c.WatermarkDetections = &WatermarkDetectionsResource{client: c}
	c.Messages = &MessagesResource{client: c}
	c.BatchInferenceJobs = &BatchInferenceJobsResource{client: c}
	c.Deployments = &DeploymentsResource{client: c}
	c.Models = &ModelsResource{client: c}
	c.Lora = &LoraResource{client: c}
	c.DeploymentShapes = &DeploymentShapesResource{client: c}
	c.DeploymentShapeVersions = &DeploymentShapeVersionsResource{client: c}
	c.Datasets = &DatasetsResource{client: c}
	c.SupervisedFineTuningJobs = &SupervisedFineTuningJobsResource{client: c}
	c.ReinforcementFineTuningJobs = &ReinforcementFineTuningJobsResource{client: c}
	c.ReinforcementFineTuningSteps = &ReinforcementFineTuningStepsResource{client: c}
	c.DPOJobs = &DPOJobsResource{client: c}
	c.EvaluationJobs = &EvaluationJobsResource{client: c}
	c.Evaluators = &EvaluatorsResource{client: c}
	c.Accounts = &AccountsResource{client: c}
	c.Users = &UsersResource{client: c}
	c.APIKeys = &APIKeysResource{client: c}
	c.Secrets = &SecretsResource{client: c}
}

func (c *Client) NewRequest(ctx context.Context, method, path string, body any, opts ...RequestOption) (*http.Request, error) {
	reqOpts := applyRequestOptions(opts)
	var reqBody io.Reader
	if len(reqOpts.ExtraBody) > 0 {
		var err error
		body, err = mergeExtraBody(body, reqOpts.ExtraBody)
		if err != nil {
			return nil, err
		}
	}
	if body != nil {
		payload, err := openapiMarshal(body)
		if err != nil {
			return nil, fmt.Errorf("fireworks: marshal request body: %w", err)
		}
		reqBody = bytes.NewReader(payload)
	}
	return c.newRequestWithReader(ctx, method, path, reqBody, "application/json", opts...)
}

func (c *Client) newRequestWithReader(ctx context.Context, method, path string, reqBody io.Reader, contentType string, opts ...RequestOption) (*http.Request, error) {
	if err := c.closedError(); err != nil {
		return nil, err
	}
	reqOpts := applyRequestOptions(opts)
	if strings.EqualFold(method, http.MethodGet) {
		reqBody = nil
		contentType = ""
	}
	reqURL, err := c.resolveURL(path)
	if err != nil {
		return nil, err
	}
	query := reqURL.Query()
	for key, values := range c.defaultQuery {
		for _, value := range values {
			query.Add(key, value)
		}
	}
	for key, values := range reqOpts.Query {
		query.Del(key)
		for _, value := range values {
			query.Add(key, value)
		}
	}
	reqURL.RawQuery = query.Encode()

	req, err := http.NewRequestWithContext(ctx, method, reqURL.String(), reqBody)
	if err != nil {
		return nil, err
	}

	for key, values := range c.platformHeaders() {
		for _, value := range values {
			req.Header.Add(key, value)
		}
	}
	req.Header.Set("Accept", "application/json")
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	req.Header.Set("User-Agent", "Fireworks/Go "+Version)
	if c.workloadIdentity == nil {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	req.Header.Set("X-Stainless-Async", "false")
	readTimeout := c.timeout
	if reqOpts.Timeout > 0 {
		readTimeout = reqOpts.Timeout
	}
	req.Header.Set("X-Stainless-Read-Timeout", readTimeoutHeader(readTimeout))
	for key, values := range c.defaultHeaders {
		if values == nil {
			omitRequestHeader(req.Header, key)
			continue
		}
		req.Header.Del(key)
		for _, value := range values {
			req.Header.Add(key, value)
		}
	}
	for key, values := range reqOpts.Headers {
		if values == nil {
			omitRequestHeader(req.Header, key)
			continue
		}
		req.Header.Del(key)
		for _, value := range values {
			req.Header.Add(key, value)
		}
	}
	if strings.EqualFold(method, http.MethodGet) {
		req.Header.Del("Content-Type")
	}

	if c.workloadIdentity != nil {
		if !setsAuthorization(c.defaultHeaders) && !setsAuthorization(reqOpts.Headers) && sameOrigin(req.URL, c.baseURL) {
			token, err := c.workloadIdentity.token(ctx)
			if err != nil {
				return nil, err
			}
			req.Header.Set("Authorization", "Bearer "+token)
			req = req.WithContext(context.WithValue(req.Context(), workloadIdentityRequestKey{}, true))
		}
	}

	return req, nil
}

func (c *Client) MultipartRequest(ctx context.Context, method, path string, fields map[string]any, files map[string]File, out any, opts ...RequestOption) error {
	reqOpts := applyRequestOptions(opts)
	var reqBody bytes.Buffer
	writer := multipart.NewWriter(&reqBody)
	if boundary, ok, err := c.multipartBoundary(reqOpts); err != nil {
		return err
	} else if ok {
		if err := writer.SetBoundary(boundary); err != nil {
			return fmt.Errorf("fireworks: invalid multipart boundary: %w", err)
		}
	}
	for key, value := range reqOpts.ExtraBody {
		if fields == nil {
			fields = make(map[string]any)
		}
		fields[key] = value
	}
	for key, value := range fields {
		if err := writeMultipartField(writer, key, value); err != nil {
			return err
		}
	}
	for key, file := range files {
		if err := writeMultipartFile(writer, key, file); err != nil {
			return err
		}
	}
	if err := writer.Close(); err != nil {
		return err
	}

	ctx, cancel := contextWithRequestTimeout(ctx, opts)
	if cancel != nil {
		defer cancel()
	}
	req, err := c.newRequestWithReader(ctx, method, path, &reqBody, writer.FormDataContentType(), opts...)
	if err != nil {
		return err
	}
	if shouldSetMultipartContentType(req.Header.Get("Content-Type")) {
		req.Header.Set("Content-Type", writer.FormDataContentType())
	}
	maxRetries := c.maxRetries
	if reqOpts.MaxRetries != nil {
		maxRetries = *reqOpts.MaxRetries
	}
	return c.do(req, out, maxRetries, followRedirects(reqOpts))
}

func (c *Client) Do(req *http.Request, out any) error {
	return c.do(req, out, c.maxRetries, true)
}

func (c *Client) do(req *http.Request, out any, maxRetries int, followRedirects bool) error {
	resp, err := c.doResponse(req, maxRetries, followRedirects)
	if err != nil {
		return err
	}
	body := resp.Body
	if out == nil || len(strings.TrimSpace(string(body))) == 0 {
		return nil
	}
	if err := json.Unmarshal(body, out); err != nil {
		return responseValidationError(resp, body, err)
	}
	return nil
}

func (c *Client) DoBytes(req *http.Request) ([]byte, error) {
	return c.doBytes(req, c.maxRetries, true)
}

func (c *Client) doBytes(req *http.Request, maxRetries int, followRedirects bool) ([]byte, error) {
	resp, err := c.doResponse(req, maxRetries, followRedirects)
	if err != nil {
		return nil, err
	}
	return resp.Body, nil
}

func (c *Client) DoResponse(req *http.Request) (*APIResponse, error) {
	return c.doResponse(req, c.maxRetries, true)
}

func (c *Client) doResponse(req *http.Request, maxRetries int, followRedirects bool) (*APIResponse, error) {
	if err := c.closedError(); err != nil {
		return nil, err
	}
	var bodyCopy []byte
	if req.Body != nil {
		payload, err := io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		bodyCopy = payload
		req.Body = io.NopCloser(bytes.NewReader(payload))
	}

	retries := maxRetries
	if retries < 0 {
		retries = 0
	}

	var lastErr error
	nextRetryDelay := retryDelay(0)
	for attempt := 0; attempt <= retries; attempt++ {
		if attempt > 0 {
			timer := time.NewTimer(nextRetryDelay)
			select {
			case <-req.Context().Done():
				timer.Stop()
				return nil, req.Context().Err()
			case <-timer.C:
			}
		}

		attemptReq := req.Clone(req.Context())
		attemptReq.Header = req.Header.Clone()
		if shouldSetRetryCountHeader(req.Header) {
			attemptReq.Header.Set("X-Stainless-Retry-Count", strconv.Itoa(attempt))
		}
		if len(bodyCopy) > 0 {
			attemptReq.Body = io.NopCloser(bytes.NewReader(bodyCopy))
			attemptReq.GetBody = func() (io.ReadCloser, error) {
				return io.NopCloser(bytes.NewReader(bodyCopy)), nil
			}
		}

		resp, err := c.sendRequest(attemptReq, followRedirects, attempt < retries && attempt == 0)
		if err != nil {
			lastErr = err
			if attempt < retries && shouldRetryError(err) {
				nextRetryDelay = retryDelay(attempt)
				continue
			}
			return nil, requestError(attemptReq, err)
		}

		body, readErr := io.ReadAll(resp.Body)
		closeErr := resp.Body.Close()
		if readErr != nil {
			lastErr = readErr
			if attempt < retries && shouldRetryError(readErr) {
				nextRetryDelay = retryDelay(attempt)
				continue
			}
			return nil, readErr
		}
		if closeErr != nil {
			return nil, closeErr
		}

		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			return &APIResponse{
				Request:      attemptReq,
				StatusCode:   resp.StatusCode,
				Status:       resp.Status,
				Header:       resp.Header.Clone(),
				Body:         append([]byte(nil), body...),
				RequestID:    resp.Header.Get("X-Request-ID"),
				RetriesTaken: attempt,
			}, nil
		}

		if attempt < retries && shouldRetryResponse(resp, body) {
			lastErr = statusError(resp, body)
			nextRetryDelay = retryDelayForResponse(resp, attempt)
			continue
		}
		return nil, statusError(resp, body)
	}

	return nil, lastErr
}

func (c *Client) Request(ctx context.Context, method, path string, body any, out any, opts ...RequestOption) error {
	reqOpts := applyRequestOptions(opts)
	ctx, cancel := contextWithRequestTimeout(ctx, opts)
	if cancel != nil {
		defer cancel()
	}
	req, err := c.NewRequest(ctx, method, path, body, opts...)
	if err != nil {
		return err
	}
	maxRetries := c.maxRetries
	if reqOpts.MaxRetries != nil {
		maxRetries = *reqOpts.MaxRetries
	}
	return c.do(req, out, maxRetries, followRedirects(reqOpts))
}

func (c *Client) RequestRaw(ctx context.Context, method, path string, body any, opts ...RequestOption) ([]byte, error) {
	resp, err := c.RequestResponse(ctx, method, path, body, opts...)
	if err != nil {
		return nil, err
	}
	return resp.Body, nil
}

func (c *Client) RequestResponse(ctx context.Context, method, path string, body any, opts ...RequestOption) (*APIResponse, error) {
	reqOpts := applyRequestOptions(opts)
	ctx, cancel := contextWithRequestTimeout(ctx, opts)
	if cancel != nil {
		defer cancel()
	}
	req, err := c.NewRequest(ctx, method, path, body, opts...)
	if err != nil {
		return nil, err
	}
	maxRetries := c.maxRetries
	if reqOpts.MaxRetries != nil {
		maxRetries = *reqOpts.MaxRetries
	}
	return c.doResponse(req, maxRetries, followRedirects(reqOpts))
}

func (c *Client) RequestText(ctx context.Context, method, path string, body any, opts ...RequestOption) (string, error) {
	bodyBytes, err := c.RequestRaw(ctx, method, path, body, opts...)
	if err != nil {
		return "", err
	}
	return string(bodyBytes), nil
}

func (c *Client) RequestBytes(ctx context.Context, method, path string, content []byte, out any, opts ...RequestOption) error {
	reqOpts := applyRequestOptions(opts)
	ctx, cancel := contextWithRequestTimeout(ctx, opts)
	if cancel != nil {
		defer cancel()
	}
	req, err := c.newRequestWithReader(ctx, method, path, bytes.NewReader(content), "application/octet-stream", opts...)
	if err != nil {
		return err
	}
	maxRetries := c.maxRetries
	if reqOpts.MaxRetries != nil {
		maxRetries = *reqOpts.MaxRetries
	}
	return c.do(req, out, maxRetries, followRedirects(reqOpts))
}

func (c *Client) RequestBytesRaw(ctx context.Context, method, path string, content []byte, opts ...RequestOption) ([]byte, error) {
	resp, err := c.RequestBytesResponse(ctx, method, path, content, opts...)
	if err != nil {
		return nil, err
	}
	return resp.Body, nil
}

func (c *Client) RequestBytesResponse(ctx context.Context, method, path string, content []byte, opts ...RequestOption) (*APIResponse, error) {
	reqOpts := applyRequestOptions(opts)
	ctx, cancel := contextWithRequestTimeout(ctx, opts)
	if cancel != nil {
		defer cancel()
	}
	req, err := c.newRequestWithReader(ctx, method, path, bytes.NewReader(content), "application/octet-stream", opts...)
	if err != nil {
		return nil, err
	}
	maxRetries := c.maxRetries
	if reqOpts.MaxRetries != nil {
		maxRetries = *reqOpts.MaxRetries
	}
	return c.doResponse(req, maxRetries, followRedirects(reqOpts))
}

func (c *Client) RequestBytesText(ctx context.Context, method, path string, content []byte, opts ...RequestOption) (string, error) {
	bodyBytes, err := c.RequestBytesRaw(ctx, method, path, content, opts...)
	if err != nil {
		return "", err
	}
	return string(bodyBytes), nil
}

func (c *Client) RequestReader(ctx context.Context, method, path string, content io.Reader, opts ...RequestOption) error {
	reqOpts := applyRequestOptions(opts)
	ctx, cancel := contextWithRequestTimeout(ctx, opts)
	if cancel != nil {
		defer cancel()
	}
	req, err := c.newRequestWithReader(ctx, method, path, content, "application/octet-stream", opts...)
	if err != nil {
		return err
	}
	maxRetries := c.maxRetries
	if reqOpts.MaxRetries != nil {
		maxRetries = *reqOpts.MaxRetries
	}
	return c.do(req, nil, maxRetries, followRedirects(reqOpts))
}

func (c *Client) RequestReaderResponse(ctx context.Context, method, path string, content io.Reader, opts ...RequestOption) (*APIResponse, error) {
	reqOpts := applyRequestOptions(opts)
	ctx, cancel := contextWithRequestTimeout(ctx, opts)
	if cancel != nil {
		defer cancel()
	}
	req, err := c.newRequestWithReader(ctx, method, path, content, "application/octet-stream", opts...)
	if err != nil {
		return nil, err
	}
	maxRetries := c.maxRetries
	if reqOpts.MaxRetries != nil {
		maxRetries = *reqOpts.MaxRetries
	}
	return c.doResponse(req, maxRetries, followRedirects(reqOpts))
}

func (c *Client) RequestReaderRaw(ctx context.Context, method, path string, content io.Reader, opts ...RequestOption) ([]byte, error) {
	resp, err := c.RequestReaderResponse(ctx, method, path, content, opts...)
	if err != nil {
		return nil, err
	}
	return resp.Body, nil
}

func (c *Client) RequestReaderText(ctx context.Context, method, path string, content io.Reader, opts ...RequestOption) (string, error) {
	bodyBytes, err := c.RequestReaderRaw(ctx, method, path, content, opts...)
	if err != nil {
		return "", err
	}
	return string(bodyBytes), nil
}

func (c *Client) Get(ctx context.Context, path string, opts ...RequestOption) (Response, error) {
	var out Response
	err := c.Request(ctx, http.MethodGet, path, nil, &out, opts...)
	return out, err
}

func (c *Client) GetRaw(ctx context.Context, path string, opts ...RequestOption) ([]byte, error) {
	return c.RequestRaw(ctx, http.MethodGet, path, nil, opts...)
}

func (c *Client) GetResponse(ctx context.Context, path string, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestResponse(ctx, http.MethodGet, path, nil, opts...)
}

func (c *Client) GetText(ctx context.Context, path string, opts ...RequestOption) (string, error) {
	return c.RequestText(ctx, http.MethodGet, path, nil, opts...)
}

func (c *Client) Post(ctx context.Context, path string, body any, opts ...RequestOption) (Response, error) {
	var out Response
	err := c.Request(ctx, http.MethodPost, path, body, &out, opts...)
	return out, err
}

func (c *Client) PostRaw(ctx context.Context, path string, body any, opts ...RequestOption) ([]byte, error) {
	return c.RequestRaw(ctx, http.MethodPost, path, body, opts...)
}

func (c *Client) PostResponse(ctx context.Context, path string, body any, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestResponse(ctx, http.MethodPost, path, body, opts...)
}

func (c *Client) PostText(ctx context.Context, path string, body any, opts ...RequestOption) (string, error) {
	return c.RequestText(ctx, http.MethodPost, path, body, opts...)
}

func (c *Client) PostBytes(ctx context.Context, path string, content []byte, opts ...RequestOption) (Response, error) {
	var out Response
	err := c.RequestBytes(ctx, http.MethodPost, path, content, &out, opts...)
	return out, err
}

func (c *Client) PostBytesRaw(ctx context.Context, path string, content []byte, opts ...RequestOption) ([]byte, error) {
	return c.RequestBytesRaw(ctx, http.MethodPost, path, content, opts...)
}

func (c *Client) PostBytesResponse(ctx context.Context, path string, content []byte, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestBytesResponse(ctx, http.MethodPost, path, content, opts...)
}

func (c *Client) PostBytesText(ctx context.Context, path string, content []byte, opts ...RequestOption) (string, error) {
	return c.RequestBytesText(ctx, http.MethodPost, path, content, opts...)
}

func (c *Client) PostReader(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (Response, error) {
	resp, err := c.RequestReaderResponse(ctx, http.MethodPost, path, content, opts...)
	if err != nil {
		return nil, err
	}
	var out Response
	if len(resp.Body) == 0 {
		return out, nil
	}
	if err := json.Unmarshal(resp.Body, &out); err != nil {
		return nil, responseValidationError(resp, resp.Body, err)
	}
	return out, nil
}

func (c *Client) PostReaderRaw(ctx context.Context, path string, content io.Reader, opts ...RequestOption) ([]byte, error) {
	return c.RequestReaderRaw(ctx, http.MethodPost, path, content, opts...)
}

func (c *Client) PostReaderResponse(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestReaderResponse(ctx, http.MethodPost, path, content, opts...)
}

func (c *Client) PostReaderText(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (string, error) {
	return c.RequestReaderText(ctx, http.MethodPost, path, content, opts...)
}

func (c *Client) Patch(ctx context.Context, path string, body any, opts ...RequestOption) (Response, error) {
	var out Response
	err := c.Request(ctx, http.MethodPatch, path, body, &out, opts...)
	return out, err
}

func (c *Client) PatchRaw(ctx context.Context, path string, body any, opts ...RequestOption) ([]byte, error) {
	return c.RequestRaw(ctx, http.MethodPatch, path, body, opts...)
}

func (c *Client) PatchResponse(ctx context.Context, path string, body any, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestResponse(ctx, http.MethodPatch, path, body, opts...)
}

func (c *Client) PatchText(ctx context.Context, path string, body any, opts ...RequestOption) (string, error) {
	return c.RequestText(ctx, http.MethodPatch, path, body, opts...)
}

func (c *Client) PatchBytes(ctx context.Context, path string, content []byte, opts ...RequestOption) (Response, error) {
	var out Response
	err := c.RequestBytes(ctx, http.MethodPatch, path, content, &out, opts...)
	return out, err
}

func (c *Client) PatchBytesRaw(ctx context.Context, path string, content []byte, opts ...RequestOption) ([]byte, error) {
	return c.RequestBytesRaw(ctx, http.MethodPatch, path, content, opts...)
}

func (c *Client) PatchBytesResponse(ctx context.Context, path string, content []byte, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestBytesResponse(ctx, http.MethodPatch, path, content, opts...)
}

func (c *Client) PatchBytesText(ctx context.Context, path string, content []byte, opts ...RequestOption) (string, error) {
	return c.RequestBytesText(ctx, http.MethodPatch, path, content, opts...)
}

func (c *Client) PatchReader(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (Response, error) {
	resp, err := c.RequestReaderResponse(ctx, http.MethodPatch, path, content, opts...)
	if err != nil {
		return nil, err
	}
	var out Response
	if len(resp.Body) == 0 {
		return out, nil
	}
	if err := json.Unmarshal(resp.Body, &out); err != nil {
		return nil, responseValidationError(resp, resp.Body, err)
	}
	return out, nil
}

func (c *Client) PatchReaderRaw(ctx context.Context, path string, content io.Reader, opts ...RequestOption) ([]byte, error) {
	return c.RequestReaderRaw(ctx, http.MethodPatch, path, content, opts...)
}

func (c *Client) PatchReaderResponse(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestReaderResponse(ctx, http.MethodPatch, path, content, opts...)
}

func (c *Client) PatchReaderText(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (string, error) {
	return c.RequestReaderText(ctx, http.MethodPatch, path, content, opts...)
}

func (c *Client) Put(ctx context.Context, path string, body any, opts ...RequestOption) (Response, error) {
	var out Response
	err := c.Request(ctx, http.MethodPut, path, body, &out, opts...)
	return out, err
}

func (c *Client) PutRaw(ctx context.Context, path string, body any, opts ...RequestOption) ([]byte, error) {
	return c.RequestRaw(ctx, http.MethodPut, path, body, opts...)
}

func (c *Client) PutResponse(ctx context.Context, path string, body any, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestResponse(ctx, http.MethodPut, path, body, opts...)
}

func (c *Client) PutText(ctx context.Context, path string, body any, opts ...RequestOption) (string, error) {
	return c.RequestText(ctx, http.MethodPut, path, body, opts...)
}

func (c *Client) PutBytes(ctx context.Context, path string, content []byte, opts ...RequestOption) (Response, error) {
	var out Response
	err := c.RequestBytes(ctx, http.MethodPut, path, content, &out, opts...)
	return out, err
}

func (c *Client) PutBytesRaw(ctx context.Context, path string, content []byte, opts ...RequestOption) ([]byte, error) {
	return c.RequestBytesRaw(ctx, http.MethodPut, path, content, opts...)
}

func (c *Client) PutBytesResponse(ctx context.Context, path string, content []byte, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestBytesResponse(ctx, http.MethodPut, path, content, opts...)
}

func (c *Client) PutBytesText(ctx context.Context, path string, content []byte, opts ...RequestOption) (string, error) {
	return c.RequestBytesText(ctx, http.MethodPut, path, content, opts...)
}

func (c *Client) PutReader(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (Response, error) {
	resp, err := c.RequestReaderResponse(ctx, http.MethodPut, path, content, opts...)
	if err != nil {
		return nil, err
	}
	var out Response
	if len(resp.Body) == 0 {
		return out, nil
	}
	if err := json.Unmarshal(resp.Body, &out); err != nil {
		return nil, responseValidationError(resp, resp.Body, err)
	}
	return out, nil
}

func (c *Client) PutReaderRaw(ctx context.Context, path string, content io.Reader, opts ...RequestOption) ([]byte, error) {
	return c.RequestReaderRaw(ctx, http.MethodPut, path, content, opts...)
}

func (c *Client) PutReaderResponse(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestReaderResponse(ctx, http.MethodPut, path, content, opts...)
}

func (c *Client) PutReaderText(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (string, error) {
	return c.RequestReaderText(ctx, http.MethodPut, path, content, opts...)
}

func (c *Client) Delete(ctx context.Context, path string, body any, opts ...RequestOption) (Response, error) {
	var out Response
	err := c.Request(ctx, http.MethodDelete, path, body, &out, opts...)
	return out, err
}

func (c *Client) DeleteRaw(ctx context.Context, path string, body any, opts ...RequestOption) ([]byte, error) {
	return c.RequestRaw(ctx, http.MethodDelete, path, body, opts...)
}

func (c *Client) DeleteResponse(ctx context.Context, path string, body any, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestResponse(ctx, http.MethodDelete, path, body, opts...)
}

func (c *Client) DeleteText(ctx context.Context, path string, body any, opts ...RequestOption) (string, error) {
	return c.RequestText(ctx, http.MethodDelete, path, body, opts...)
}

func (c *Client) DeleteBytes(ctx context.Context, path string, content []byte, opts ...RequestOption) (Response, error) {
	var out Response
	err := c.RequestBytes(ctx, http.MethodDelete, path, content, &out, opts...)
	return out, err
}

func (c *Client) DeleteBytesRaw(ctx context.Context, path string, content []byte, opts ...RequestOption) ([]byte, error) {
	return c.RequestBytesRaw(ctx, http.MethodDelete, path, content, opts...)
}

func (c *Client) DeleteBytesResponse(ctx context.Context, path string, content []byte, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestBytesResponse(ctx, http.MethodDelete, path, content, opts...)
}

func (c *Client) DeleteBytesText(ctx context.Context, path string, content []byte, opts ...RequestOption) (string, error) {
	return c.RequestBytesText(ctx, http.MethodDelete, path, content, opts...)
}

func (c *Client) DeleteReader(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (Response, error) {
	resp, err := c.RequestReaderResponse(ctx, http.MethodDelete, path, content, opts...)
	if err != nil {
		return nil, err
	}
	var out Response
	if len(resp.Body) == 0 {
		return out, nil
	}
	if err := json.Unmarshal(resp.Body, &out); err != nil {
		return nil, responseValidationError(resp, resp.Body, err)
	}
	return out, nil
}

func (c *Client) DeleteReaderRaw(ctx context.Context, path string, content io.Reader, opts ...RequestOption) ([]byte, error) {
	return c.RequestReaderRaw(ctx, http.MethodDelete, path, content, opts...)
}

func (c *Client) DeleteReaderResponse(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (*APIResponse, error) {
	return c.RequestReaderResponse(ctx, http.MethodDelete, path, content, opts...)
}

func (c *Client) DeleteReaderText(ctx context.Context, path string, content io.Reader, opts ...RequestOption) (string, error) {
	return c.RequestReaderText(ctx, http.MethodDelete, path, content, opts...)
}

func (c *Client) Raw(ctx context.Context, method, path string, body any, opts ...RequestOption) (*http.Response, error) {
	reqOpts := applyRequestOptions(opts)
	ctx, cancel := contextWithRequestTimeout(ctx, opts)
	req, err := c.NewRequest(ctx, method, path, body, opts...)
	if err != nil {
		if cancel != nil {
			cancel()
		}
		return nil, err
	}
	resp, err := c.sendRequest(req, followRedirects(reqOpts), false)
	if err != nil {
		if cancel != nil {
			cancel()
		}
		return nil, requestError(req, err)
	}
	if cancel != nil {
		if resp.Body != nil {
			resp.Body = &cancelReadCloser{ReadCloser: resp.Body, cancel: cancel}
		} else {
			cancel()
		}
	}
	return resp, nil
}

func (c *Client) httpClientForRequest(followRedirects bool) *http.Client {
	if followRedirects {
		return c.httpClient
	}
	noRedirectClient := *c.httpClient
	noRedirectClient.CheckRedirect = func(_ *http.Request, _ []*http.Request) error {
		return http.ErrUseLastResponse
	}
	return &noRedirectClient
}

func followRedirects(opts RequestOptions) bool {
	return opts.FollowRedirects == nil || *opts.FollowRedirects
}

func (c *Client) resolveAccountID(opts RequestOptions) (string, error) {
	if opts.AccountID != "" {
		return opts.AccountID, nil
	}
	if c.accountID != "" {
		return c.accountID, nil
	}
	return "", &Error{Message: "missing account_id argument; provide it with WithDefaultAccountID, FIREWORKS_ACCOUNT_ID, or per request with WithAccountID"}
}

func (c *Client) managementPath(path string) string {
	if c.baseURLOverridden {
		return path
	}
	return defaultBaseURL + path
}

func (c *Client) inferencePath(path string) string {
	if c.baseURLOverridden {
		return path
	}
	return defaultBaseURL + "/inference" + path
}

func (c *Client) resolveURL(path string) (*url.URL, error) {
	if strings.HasPrefix(path, "http://") || strings.HasPrefix(path, "https://") {
		return url.Parse(path)
	}
	base := *c.baseURL
	rel, err := url.Parse(path)
	if err != nil {
		return nil, err
	}
	base.RawQuery = ""
	base.Fragment = ""

	basePath := strings.TrimRight(base.EscapedPath(), "/")
	relPath := strings.TrimLeft(rel.EscapedPath(), "/")
	escapedPath := basePath
	if relPath != "" {
		escapedPath += "/" + relPath
	}
	if escapedPath == "" {
		escapedPath = "/"
	}
	decodedPath, err := url.PathUnescape(escapedPath)
	if err != nil {
		return nil, err
	}
	base.Path = decodedPath
	if escapedPath != base.EscapedPath() {
		base.RawPath = escapedPath
	} else {
		base.RawPath = ""
	}
	base.RawQuery = rel.RawQuery
	base.Fragment = rel.Fragment
	return &base, nil
}

func (c *Client) platformHeaders() http.Header {
	headers := make(http.Header)
	headers.Set("X-Stainless-Lang", "go")
	headers.Set("X-Stainless-Package-Version", Version)
	headers.Set("X-Stainless-OS", runtime.GOOS)
	headers.Set("X-Stainless-Arch", runtime.GOARCH)
	headers.Set("X-Stainless-Runtime", "go")
	headers.Set("X-Stainless-Runtime-Version", runtime.Version())
	return headers
}

func DefaultHTTPClient() *http.Client {
	return defaultHTTPClient()
}

func DefaultHTTPClientWithTimeout(timeout time.Duration) *http.Client {
	return defaultHTTPClientWithTimeout(timeout)
}

func defaultHTTPClient() *http.Client {
	return defaultHTTPClientWithTimeout(defaultTimeout)
}

func defaultHTTPClientWithTimeout(timeout time.Duration) *http.Client {
	if timeout < 0 {
		timeout = defaultTimeout
	}
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.MaxConnsPerHost = DefaultMaxConnectionsPerHost
	transport.MaxIdleConnsPerHost = DefaultMaxIdleConnectionsPerHost
	transport.DialContext = (&net.Dialer{
		Timeout:   defaultConnectLimit,
		KeepAlive: 30 * time.Second,
	}).DialContext
	return &http.Client{
		Timeout:   timeout,
		Transport: transport,
	}
}

func parseCustomHeadersEnv(raw string) http.Header {
	headers := make(http.Header)
	for _, line := range strings.Split(raw, "\n") {
		colon := strings.Index(line, ":")
		if colon < 0 {
			continue
		}
		headers.Set(strings.TrimSpace(line[:colon]), strings.TrimSpace(line[colon+1:]))
	}
	return headers
}

func cloneValues(values url.Values) url.Values {
	cloned := make(url.Values)
	for key, vals := range values {
		cloned[key] = append([]string(nil), vals...)
	}
	return cloned
}

func mergeExtraBody(body any, extra map[string]any) (map[string]any, error) {
	merged := make(map[string]any)
	if body != nil {
		payload, err := openapiMarshal(body)
		if err != nil {
			return nil, fmt.Errorf("fireworks: marshal request body: %w", err)
		}
		if err := json.Unmarshal(payload, &merged); err != nil {
			return nil, fmt.Errorf("fireworks: merge extra body: %w", err)
		}
	}
	for key, value := range extra {
		merged[key] = value
	}
	return merged, nil
}

func contextWithRequestTimeout(ctx context.Context, opts []RequestOption) (context.Context, context.CancelFunc) {
	reqOpts := applyRequestOptions(opts)
	if reqOpts.Timeout <= 0 {
		return ctx, nil
	}
	return context.WithTimeout(ctx, reqOpts.Timeout)
}

type cancelReadCloser struct {
	io.ReadCloser
	cancel context.CancelFunc
}

func (r *cancelReadCloser) Close() error {
	err := r.ReadCloser.Close()
	r.cancel()
	return err
}

func (c *Client) multipartBoundary(opts RequestOptions) (string, bool, error) {
	headers := make(http.Header)
	mergeEffectiveHeaders(headers, c.defaultHeaders)
	mergeEffectiveHeaders(headers, opts.Headers)
	contentType := headers.Get("Content-Type")
	if !strings.HasPrefix(strings.ToLower(contentType), "multipart/form-data") {
		return "", false, nil
	}
	_, params, err := mime.ParseMediaType(contentType)
	if err != nil {
		return "", false, fmt.Errorf("fireworks: parse multipart content type: %w", err)
	}
	boundary := params["boundary"]
	return boundary, boundary != "", nil
}

func shouldSetMultipartContentType(contentType string) bool {
	if !strings.HasPrefix(strings.ToLower(contentType), "multipart/form-data") {
		return false
	}
	_, params, err := mime.ParseMediaType(contentType)
	return err != nil || params["boundary"] == ""
}

func mergeEffectiveHeaders(dst, src http.Header) {
	for key, values := range src {
		dst.Del(key)
		if values == nil {
			continue
		}
		for _, value := range values {
			dst.Add(key, value)
		}
	}
}

func writeMultipartField(writer *multipart.Writer, key string, value any) error {
	switch v := value.(type) {
	case nil:
		return nil
	case string:
		return writer.WriteField(key, v)
	case bool:
		return writer.WriteField(key, strconv.FormatBool(v))
	case []string:
		for _, item := range v {
			if err := writer.WriteField(key+"[]", item); err != nil {
				return err
			}
		}
		return nil
	case []byte:
		return writer.WriteField(key, string(v))
	case []any:
		for _, item := range v {
			if item == nil {
				continue
			}
			if err := writeMultipartField(writer, key+"[]", item); err != nil {
				return err
			}
		}
		return nil
	case map[string]any:
		for subkey, subvalue := range v {
			if err := writeMultipartField(writer, key+"["+subkey+"]", subvalue); err != nil {
				return err
			}
		}
		return nil
	default:
		reflected := reflect.ValueOf(value)
		if reflected.IsValid() && reflected.Kind() == reflect.Map {
			for _, mapKey := range reflected.MapKeys() {
				if err := writeMultipartField(writer, key+"["+fmt.Sprint(mapKey.Interface())+"]", reflected.MapIndex(mapKey).Interface()); err != nil {
					return err
				}
			}
			return nil
		}
		if reflected.IsValid() && (reflected.Kind() == reflect.Slice || reflected.Kind() == reflect.Array) {
			for i := 0; i < reflected.Len(); i++ {
				item := reflected.Index(i).Interface()
				if item == nil {
					continue
				}
				if err := writeMultipartField(writer, key+"[]", item); err != nil {
					return err
				}
			}
			return nil
		}
		return writer.WriteField(key, queryPrimitiveString(v))
	}
}

func writeMultipartFile(writer *multipart.Writer, key string, file File) error {
	if file.Content == nil {
		return &Error{Message: "multipart file content must be set"}
	}
	filename := file.Filename
	if filename == "" {
		filename = key
	}

	var part io.Writer
	var err error
	if file.ContentType == "" {
		part, err = writer.CreateFormFile(key, filename)
	} else {
		header := make(textproto.MIMEHeader)
		header.Set("Content-Disposition", mime.FormatMediaType("form-data", map[string]string{
			"name":     key,
			"filename": filename,
		}))
		header.Set("Content-Type", file.ContentType)
		part, err = writer.CreatePart(header)
	}
	if err != nil {
		return err
	}
	if _, err := io.Copy(part, file.Content); err != nil {
		return err
	}
	return nil
}

func omitRequestHeader(headers http.Header, key string) {
	headers.Del(key)
	if strings.EqualFold(key, "X-Stainless-Retry-Count") {
		headers[http.CanonicalHeaderKey(key)] = nil
		return
	}
	if strings.EqualFold(key, "User-Agent") {
		headers.Set(key, "")
	}
}

func shouldSetRetryCountHeader(headers http.Header) bool {
	_, ok := headers[http.CanonicalHeaderKey("X-Stainless-Retry-Count")]
	return !ok
}

func readTimeoutHeader(timeout time.Duration) string {
	if timeout < 0 {
		timeout = defaultTimeout
	}
	return strconv.FormatFloat(timeout.Seconds(), 'f', -1, 64)
}

func addQueryValue(values url.Values, key string, value any) {
	addQueryItem(values, key, value)
}

func addQueryItem(values url.Values, key string, value any) {
	switch v := value.(type) {
	case nil:
		return
	case string:
		values.Set(key, v)
	case []string:
		values.Set(key, strings.Join(v, ","))
	case []int:
		parts := make([]string, 0, len(v))
		for _, item := range v {
			parts = append(parts, strconv.Itoa(item))
		}
		values.Set(key, strings.Join(parts, ","))
	case []int64:
		parts := make([]string, 0, len(v))
		for _, item := range v {
			parts = append(parts, strconv.FormatInt(item, 10))
		}
		values.Set(key, strings.Join(parts, ","))
	case []float64:
		parts := make([]string, 0, len(v))
		for _, item := range v {
			parts = append(parts, strconv.FormatFloat(item, 'f', -1, 64))
		}
		values.Set(key, strings.Join(parts, ","))
	case []bool:
		parts := make([]string, 0, len(v))
		for _, item := range v {
			parts = append(parts, strconv.FormatBool(item))
		}
		values.Set(key, strings.Join(parts, ","))
	case []any:
		parts := make([]string, 0, len(v))
		for _, item := range v {
			if item == nil {
				continue
			}
			parts = append(parts, queryPrimitiveString(item))
		}
		values.Set(key, strings.Join(parts, ","))
	case map[string]any:
		for subkey, subvalue := range v {
			addQueryItem(values, key+"["+subkey+"]", subvalue)
		}
	default:
		reflected := reflect.ValueOf(value)
		if reflected.IsValid() && reflected.Kind() == reflect.Map {
			for _, mapKey := range reflected.MapKeys() {
				addQueryItem(values, key+"["+fmt.Sprint(mapKey.Interface())+"]", reflected.MapIndex(mapKey).Interface())
			}
			return
		}
		if reflected.IsValid() && (reflected.Kind() == reflect.Slice || reflected.Kind() == reflect.Array) {
			parts := make([]string, 0, reflected.Len())
			for i := 0; i < reflected.Len(); i++ {
				item := reflected.Index(i).Interface()
				if item == nil {
					continue
				}
				parts = append(parts, queryPrimitiveString(item))
			}
			values.Set(key, strings.Join(parts, ","))
			return
		}
		values.Set(key, queryPrimitiveString(v))
	}
}

func queryPrimitiveString(value any) string {
	switch v := value.(type) {
	case bool:
		return strconv.FormatBool(v)
	case string:
		return v
	default:
		return fmt.Sprint(v)
	}
}

func retryDelay(attempt int) time.Duration {
	multiplier := math.Pow(2, float64(attempt))
	delay := time.Duration(float64(initialRetryDelay) * multiplier)
	if delay > maxRetryDelay {
		delay = maxRetryDelay
	}
	jitter := 1 - (0.25 * rand.Float64())
	return time.Duration(float64(delay) * jitter)
}

func retryDelayForResponse(resp *http.Response, attempt int) time.Duration {
	if resp != nil {
		if delay, ok := parseRetryAfter(resp.Header); ok {
			return delay
		}
	}
	return retryDelay(attempt)
}

func parseRetryAfter(headers http.Header) (time.Duration, bool) {
	if headers == nil {
		return 0, false
	}
	if raw := headers.Get("retry-after-ms"); raw != "" {
		if ms, err := strconv.ParseFloat(raw, 64); err == nil {
			if ms > 0 && ms <= float64(time.Minute/time.Millisecond) {
				return time.Duration(ms * float64(time.Millisecond)), true
			}
		}
	}
	if raw := headers.Get("retry-after"); raw != "" {
		if seconds, err := strconv.ParseFloat(raw, 64); err == nil {
			if seconds > 0 && seconds <= float64(time.Minute/time.Second) {
				return time.Duration(seconds * float64(time.Second)), true
			}
		}
		if retryAt, err := http.ParseTime(raw); err == nil {
			delay := time.Until(retryAt)
			if isReasonableRetryDelay(delay) {
				return delay, true
			}
		}
	}
	return 0, false
}

func isReasonableRetryDelay(delay time.Duration) bool {
	return delay > 0 && delay <= time.Minute
}

func shouldRetryError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, io.ErrUnexpectedEOF) {
		return true
	}
	var netErr net.Error
	return errors.As(err, &netErr)
}

func shouldRetryResponse(resp *http.Response, _ []byte) bool {
	if resp == nil {
		return false
	}
	if resp.Header.Get("X-Should-Retry") == "true" {
		return true
	}
	if resp.Header.Get("X-Should-Retry") == "false" {
		return false
	}
	switch resp.StatusCode {
	case http.StatusRequestTimeout, http.StatusConflict, http.StatusTooManyRequests:
		return true
	default:
		return resp.StatusCode >= 500
	}
}
