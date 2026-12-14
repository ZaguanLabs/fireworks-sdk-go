package sdk

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"strings"
	"sync"

	fireworks "github.com/ZaguanLabs/fireworks-sdk-go"
)

// WorkloadIdentity uses the same subject token providers as the inference SDK.
type WorkloadIdentity = fireworks.WorkloadIdentity

// TrainingTokenExchangeURL returns the control-plane exchange route for a trainer or sampler.
func TrainingTokenExchangeURL(base string) string {
	base = strings.TrimRight(base, "/")
	for _, marker := range []string{"/training/v1", "/inference"} {
		if before, after, ok := strings.Cut(base, marker); ok && (after == "" || strings.HasPrefix(after, "/")) {
			base = before
			break
		}
	}
	if base == "" || base == DefaultFireworksAPIURL {
		base = "https://gateway.fireworks.ai"
	}
	return base + "/v1/oauth/token"
}

type trainingCredentials struct {
	once      sync.Once
	identity  *WorkloadIdentity
	auth      *fireworks.WorkloadIdentityAuth
	err       error
	mu        sync.Mutex
	file, key string
}

func (c *trainingCredentials) init(key, base string, client *http.Client) {
	if c.identity != nil {
		if key != "" {
			c.err = fmt.Errorf("API key and workload identity are mutually exclusive")
			return
		}
		id := *c.identity
		if id.TokenExchangeURL == "" {
			id.TokenExchangeURL = TrainingTokenExchangeURL(base)
		}
		c.auth, c.err = fireworks.NewWorkloadIdentityAuth(id, base, client)
		return
	}
	file := os.Getenv("FIREWORKS_API_KEY_FILE")
	if file == "" || key == "" || strings.HasPrefix(key, "eyJ") {
		return
	}
	if key != os.Getenv("FIREWORKS_API_KEY") {
		data, err := os.ReadFile(file)
		if err != nil || strings.TrimSpace(string(data)) != key {
			return
		}
	}
	c.file, c.key = file, key
}

// Retain the last good key during a non-atomic file replacement.
func (c *trainingCredentials) current(fallback string) string {
	if c == nil || c.file == "" {
		return fallback
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if data, err := os.ReadFile(c.file); err == nil {
		if key := strings.TrimSpace(string(data)); key != "" {
			c.key = key
		}
	}
	return c.key
}

func (c *trainingCredentials) apply(ctx context.Context, h http.Header) error {
	if c == nil {
		return nil
	}
	if c.err != nil {
		return c.err
	}
	if c.auth == nil && c.file == "" {
		return nil
	}
	key := c.current("")
	if c.auth != nil {
		var err error
		key, err = c.auth.Token(ctx)
		if err != nil {
			return err
		}
	}
	h.Set("X-Api-Key", key)
	if strings.HasPrefix(h.Get("Authorization"), "Bearer ") {
		h.Set("Authorization", "Bearer "+key)
	}
	return nil
}

// Refresh an exchanged key once on 401, and never replay a non-rewindable upload.
func (c *trainingCredentials) do(client *http.Client, req *http.Request) (*http.Response, error) {
	if c == nil || (c.auth == nil && c.err == nil && c.file == "") {
		return client.Do(req)
	}
	safe := *client
	safe.CheckRedirect = func(r *http.Request, via []*http.Request) error {
		if !strings.EqualFold(r.URL.Host, req.URL.Host) || r.URL.Scheme != req.URL.Scheme {
			return http.ErrUseLastResponse
		}
		if client.CheckRedirect != nil {
			return client.CheckRedirect(r, via)
		}
		if len(via) >= 10 {
			return fmt.Errorf("too many redirects")
		}
		return nil
	}
	for attempt := 0; ; attempt++ {
		if err := c.apply(req.Context(), req.Header); err != nil {
			if req.Body != nil {
				req.Body.Close()
			}
			return nil, err
		}
		resp, err := safe.Do(req)
		if err != nil || resp.StatusCode != http.StatusUnauthorized || c.auth == nil {
			return resp, err
		}

		if attempt != 0 || req.Body != nil && req.Body != http.NoBody && req.GetBody == nil {
			return resp, nil
		}
		replacement, err := c.auth.RefreshAfterRejection(req.Context(), req.Header.Get("X-Api-Key"))
		if err == nil && replacement == "" {
			return resp, nil
		}
		resp.Body.Close()
		if err != nil {
			return nil, err
		}
		req = req.Clone(req.Context())
		if req.GetBody != nil {
			req.Body, err = req.GetBody()
			if err != nil {
				return nil, err
			}
		}
	}
}

func WithTrainingWorkloadIdentity(id WorkloadIdentity) TrainingRestClientOption {
	return func(c *TrainingRestClient) { c.credentials = &trainingCredentials{identity: &id} }
}
func WithDeploymentWorkloadIdentity(id WorkloadIdentity) DeploymentManagerOption {
	return func(c *deploymentManagerConfig) {
		c.restOptions = append(c.restOptions, WithTrainingWorkloadIdentity(id))
	}
}
func WithDeploymentSamplerWorkloadIdentity(id WorkloadIdentity) DeploymentSamplerOption {
	// The inference endpoint may be a deployment gateway. Only the configured
	// control plane should receive the subject token.
	if id.TokenExchangeURL == "" {
		id.TokenExchangeURL = TrainingTokenExchangeURL(FireworksBaseURL(""))
	}
	return func(s *DeploymentSampler) { s.credentials = &trainingCredentials{identity: &id} }
}
func (c *TrainingRestClient) shareCredentials() TrainingRestClientOption {
	return func(other *TrainingRestClient) { other.credentials = c.credentials }
}
func (c *TrainingRestClient) deploymentCredentials() DeploymentManagerOption {
	return func(other *deploymentManagerConfig) {
		other.restOptions = append(other.restOptions, c.shareCredentials())
	}
}
func (c *TrainingRestClient) samplerCredentials() DeploymentSamplerOption {
	return func(other *DeploymentSampler) { other.credentials = c.credentials }
}
func (c *TrainingRestClient) hasCredentials() bool {
	return c.APIKey() != "" || c.credentials != nil && c.credentials.auth != nil
}
