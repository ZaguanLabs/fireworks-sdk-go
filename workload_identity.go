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
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"
)

const KubernetesServiceAccountTokenPath = "/var/run/secrets/kubernetes.io/serviceaccount/token"

type SubjectTokenProvider struct {
	TokenType string
	GetToken  func(context.Context) (string, error)
}

type WorkloadIdentity struct {
	AccountID          string
	TokenExchangeURL   string
	Provider           SubjectTokenProvider
	IdentityProviderID string
	ServiceAccountID   string
	Audience           string
	Resource           string
	ClientID           string
	RefreshBuffer      *time.Duration
}

type WorkloadIdentityError struct {
	Message    string
	StatusCode int
}

func (e *WorkloadIdentityError) Error() string { return e.Message }

func WithWorkloadIdentity(identity WorkloadIdentity) ClientOption {
	if identity.RefreshBuffer != nil {
		value := *identity.RefreshBuffer
		identity.RefreshBuffer = &value
	}
	return func(config *clientConfig) {
		config.workloadIdentity = &identity
		config.workloadIdentitySet = true
	}
}

func FileTokenProvider(path string, tokenType string) SubjectTokenProvider {
	return SubjectTokenProvider{TokenType: tokenType, GetToken: func(context.Context) (string, error) {
		data, err := os.ReadFile(path)
		if err != nil {
			return "", &WorkloadIdentityError{Message: "could not read workload identity token file"}
		}
		return strings.TrimSpace(string(data)), nil
	}}
}

func EnvTokenProvider(name string, tokenType string) SubjectTokenProvider {
	return SubjectTokenProvider{TokenType: tokenType, GetToken: func(context.Context) (string, error) {
		return strings.TrimSpace(os.Getenv(name)), nil
	}}
}

func KubernetesServiceAccountTokenProvider(path string) SubjectTokenProvider {
	if path == "" {
		path = KubernetesServiceAccountTokenPath
	}
	return FileTokenProvider(path, "jwt")
}

func AzureFederatedTokenProvider(path string) (SubjectTokenProvider, error) {
	if path == "" {
		path = os.Getenv("AZURE_FEDERATED_TOKEN_FILE")
	}
	if path == "" {
		return SubjectTokenProvider{}, &WorkloadIdentityError{Message: "AZURE_FEDERATED_TOKEN_FILE is not set"}
	}
	return FileTokenProvider(path, "jwt"), nil
}

type workloadIdentityAuth struct {
	lastRejectionRefresh time.Time
	// Keep bare selectors so WithOptions can qualify them for a new account.
	source   WorkloadIdentity
	config   WorkloadIdentity
	endpoint string
	http     *http.Client

	mu         sync.Mutex
	key        string
	refreshAt  time.Time
	expiration time.Time
}

type workloadIdentityRequestKey struct{}

func newWorkloadIdentityAuth(config *WorkloadIdentity, apiKey string, base *url.URL, transport *http.Client, accountIDs ...string) (*workloadIdentityAuth, error) {
	if config == nil {
		return nil, nil
	}
	if apiKey != "" {
		return nil, &WorkloadIdentityError{Message: "api key and workload identity are mutually exclusive"}
	}
	if config.Provider.GetToken == nil || config.Provider.TokenType != "jwt" && config.Provider.TokenType != "id" {
		return nil, &WorkloadIdentityError{Message: "workload identity requires a jwt or id token provider"}
	}
	if config.RefreshBuffer != nil && *config.RefreshBuffer < 0 {
		return nil, &WorkloadIdentityError{Message: "workload identity refresh buffer must be nonnegative"}
	}
	host := base.Hostname()
	ip := net.ParseIP(host)
	isLocal := strings.EqualFold(host, "localhost") || ip != nil && ip.IsLoopback()
	if base.User != nil || base.Host == "" || base.Scheme != "https" && !(base.Scheme == "http" && isLocal) {
		return nil, &WorkloadIdentityError{Message: "workload identity requires HTTPS except on loopback"}
	}
	endpoint := base.JoinPath("v1/oauth/token")
	endpoint.RawQuery = ""
	endpoint.Fragment = ""
	if strings.TrimRight(base.String(), "/") == defaultBaseURL {
		endpoint = base.JoinPath("inference", "v1/oauth/token")
	}

	if config.TokenExchangeURL != "" {
		parsed, err := url.Parse(config.TokenExchangeURL)
		if err != nil || parsed.Hostname() == "" || parsed.User != nil || parsed.Fragment != "" || parsed.Scheme != "https" && !(parsed.Scheme == "http" && (strings.EqualFold(parsed.Hostname(), "localhost") || net.ParseIP(parsed.Hostname()).IsLoopback())) {
			return nil, &WorkloadIdentityError{Message: "token exchange requires HTTPS except on loopback"}
		}
		endpoint = parsed
	}
	client := *transport
	client.Timeout = 10 * time.Second
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	resolved := *config
	if err := resolved.qualifySelectors(accountIDs...); err != nil {
		return nil, err
	}
	return &workloadIdentityAuth{source: *config, config: resolved, endpoint: endpoint.String(), http: &client}, nil
}

func (a *workloadIdentityAuth) token(ctx context.Context) (string, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if a.key != "" && time.Now().Before(a.refreshAt) {
		return a.key, nil
	}

	return a.refreshLocked(ctx, true)
}

func (a *workloadIdentityAuth) refreshLocked(ctx context.Context, allowCached bool) (string, error) {
	key, started, lifetime, err := a.exchange(ctx)
	if err != nil {
		if allowCached && ctx.Err() == nil && a.key != "" && time.Now().Before(a.expiration) {
			return a.key, nil
		}
		return "", err
	}
	buffer := 5 * time.Minute
	if a.config.RefreshBuffer != nil {
		buffer = *a.config.RefreshBuffer
	}
	buffer = min(buffer, lifetime/2)
	refresh := lifetime - buffer
	a.key = key
	a.expiration = started.Add(lifetime)
	a.refreshAt = started.Add(refresh - time.Duration(rand.Float64()*0.1*float64(refresh)))
	return a.key, nil
}

func (a *workloadIdentityAuth) exchange(ctx context.Context) (string, time.Time, time.Duration, error) {
	token, err := a.config.Provider.GetToken(ctx)
	if err != nil || token == "" {
		return "", time.Time{}, 0, &WorkloadIdentityError{Message: "workload identity provider did not return a token"}
	}
	subjectType := "urn:ietf:params:oauth:token-type:jwt"
	if a.config.Provider.TokenType == "id" {
		subjectType = "urn:ietf:params:oauth:token-type:id_token"
	}
	body := map[string]string{
		"grant_type":         "urn:ietf:params:oauth:grant-type:token-exchange",
		"subject_token":      token,
		"subject_token_type": subjectType,
	}
	for name, value := range map[string]string{
		"audience": a.config.Audience, "resource": a.config.Resource, "client_id": a.config.ClientID,
		"identity_provider_id": a.config.IdentityProviderID, "service_account_id": a.config.ServiceAccountID,
	} {
		if value != "" {
			body[name] = value
		}
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return "", time.Time{}, 0, err
	}
	started := time.Now()
	for attempt := 0; ; attempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, a.endpoint, bytes.NewReader(payload))
		if err != nil {
			return "", time.Time{}, 0, err
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := a.http.Do(req)
		if err == nil && resp.StatusCode >= 200 && resp.StatusCode < 300 {
			var decoded struct {
				AccessToken string  `json:"access_token"`
				ExpiresIn   float64 `json:"expires_in"`
			}
			err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&decoded)
			resp.Body.Close()
			if err != nil || decoded.AccessToken == "" || decoded.ExpiresIn <= 0 ||
				decoded.ExpiresIn >= float64(math.MaxInt64)/float64(time.Second) {
				return "", time.Time{}, 0, &WorkloadIdentityError{Message: "invalid workload identity token response"}
			}
			return decoded.AccessToken, started, time.Duration(decoded.ExpiresIn * float64(time.Second)), nil
		}
		delay := time.Duration(float64(initialRetryDelay<<attempt) * (0.5 + rand.Float64()*0.5))
		if resp != nil {
			resp.Body.Close()
			status := resp.StatusCode
			if attempt == 2 || status != http.StatusRequestTimeout && status != http.StatusTooManyRequests && status < 500 {
				return "", time.Time{}, 0, &WorkloadIdentityError{Message: fmt.Sprintf("workload identity token exchange returned HTTP %d", status), StatusCode: status}
			}
			if wait, ok := parseRetryAfter(resp.Header); ok {
				delay = min(wait, maxRetryDelay)
			}
		} else if attempt == 2 {
			return "", time.Time{}, 0, &WorkloadIdentityError{Message: "workload identity token exchange failed"}
		}
		timer := time.NewTimer(delay)
		select {
		case <-ctx.Done():
			timer.Stop()
			return "", time.Time{}, 0, ctx.Err()
		case <-timer.C:
		}
	}
}

func (a *workloadIdentityAuth) refreshAfterRejection(ctx context.Context, rejected string) (string, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	now := time.Now()
	if a.key != "" && a.key != rejected && now.Before(a.expiration) {
		return a.key, nil
	}
	if now.Sub(a.lastRejectionRefresh) < 5*time.Second {
		return "", nil
	}
	key, err := a.refreshLocked(ctx, false)
	if err == nil {
		a.lastRejectionRefresh = now
	}
	return key, err
}

func setsAuthorization(headers http.Header) bool {
	for name := range headers {
		if strings.EqualFold(name, "authorization") {
			return true
		}
	}
	return false
}

func sameOrigin(left, right *url.URL) bool {
	return strings.EqualFold(left.Scheme, right.Scheme) && strings.EqualFold(left.Host, right.Host)
}

func (c *Client) sendRequest(req *http.Request, followRedirects, retryIdentity bool) (*http.Response, error) {
	client := c.httpClientForRequest(followRedirects)
	if c.workloadIdentity == nil || req.Context().Value(workloadIdentityRequestKey{}) == nil {
		return client.Do(req)
	}
	sameOriginClient := *client
	sameOriginClient.CheckRedirect = func(redirect *http.Request, prior []*http.Request) error {
		if !sameOrigin(redirect.URL, req.URL) {
			return http.ErrUseLastResponse
		}
		if client.CheckRedirect != nil {
			return client.CheckRedirect(redirect, prior)
		}
		if len(prior) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return nil
	}
	resp, err := sameOriginClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusUnauthorized {
		return resp, err
	}
	if !retryIdentity || req.Body != nil && req.Body != http.NoBody && req.GetBody == nil {
		return resp, nil
	}
	token, err := c.workloadIdentity.refreshAfterRejection(req.Context(), strings.TrimPrefix(req.Header.Get("Authorization"), "Bearer "))
	if err == nil && token == "" {
		return resp, nil
	}
	resp.Body.Close()
	if err != nil {
		return nil, err
	}
	retry := req.Clone(req.Context())
	retry.Header.Set("Authorization", "Bearer "+token)
	if req.GetBody != nil {
		retry.Body, err = req.GetBody()
		if err != nil {
			return nil, err
		}
	}
	return sameOriginClient.Do(retry)
}

// WorkloadIdentityAuth shares an exchange cache across clients using the same identity.
type WorkloadIdentityAuth struct{ auth *workloadIdentityAuth }

func NewWorkloadIdentityAuth(config WorkloadIdentity, baseURL string, client *http.Client) (*WorkloadIdentityAuth, error) {
	base, err := url.Parse(baseURL)
	if err != nil {
		return nil, &WorkloadIdentityError{Message: "invalid workload identity base URL"}
	}
	if client == nil {
		client = http.DefaultClient
	}
	a, err := newWorkloadIdentityAuth(&config, "", base, client)
	if err != nil {
		return nil, err
	}
	return &WorkloadIdentityAuth{auth: a}, nil
}

func (a *WorkloadIdentityAuth) Token(ctx context.Context) (string, error) { return a.auth.token(ctx) }

// RefreshAfterRejection returns a replacement token, or an empty string
// when another exchange would fall inside the five-second cooldown.
func (a *WorkloadIdentityAuth) RefreshAfterRejection(ctx context.Context, rejected string) (string, error) {
	return a.auth.refreshAfterRejection(ctx, rejected)
}

func WithTokenExchangeURL(endpoint string) ClientOption {
	return func(c *clientConfig) { c.tokenExchangeURL = endpoint }
}

func (id *WorkloadIdentity) qualifySelectors(accountIDs ...string) error {
	selectors := []struct {
		field      *string
		collection string
	}{{&id.IdentityProviderID, "workloadIdentityBindings"}, {&id.ServiceAccountID, "users"}}
	account := id.AccountID
	for _, s := range selectors {
		parts := strings.Split(*s.field, "/")
		if account == "" && len(parts) == 4 && parts[0] == "accounts" && parts[2] == s.collection && parts[3] != "" {
			account = parts[1]
		}
	}
	if account == "" && len(accountIDs) > 0 {
		account = accountIDs[0]
	}
	if account == "" {
		account = os.Getenv("FIREWORKS_ACCOUNT_ID")
	}
	account = strings.TrimSpace(account)
	if strings.Contains(account, "/") {
		return &WorkloadIdentityError{Message: "account_id must be a bare account ID"}
	}
	for _, s := range selectors {
		if *s.field == "" || strings.Contains(*s.field, "/") {
			continue
		}
		if account == "" {
			return &WorkloadIdentityError{Message: "bare workload identity selectors require an account_id"}
		}
		*s.field = "accounts/" + account + "/" + s.collection + "/" + *s.field
	}
	return nil
}
