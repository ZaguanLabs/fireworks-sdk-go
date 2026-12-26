package fireworks

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestWorkloadIdentityRetriesUnauthorizedAndCaches(t *testing.T) {
	var exchanges atomic.Int32
	t.Setenv("FIREWORKS_API_KEY", "static-key-from-environment")
	t.Setenv("TEST_SUBJECT_TOKEN", "subject-one")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/oauth/token" {
			var request map[string]string
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
				t.Error(err)
			}
			attempt := exchanges.Add(1)
			subject := "subject-one"
			if attempt > 1 {
				subject = "subject-two"
			}
			if request["subject_token"] != subject || request["subject_token_type"] != "urn:ietf:params:oauth:token-type:jwt" || request["audience"] != "example" {
				t.Errorf("unexpected token exchange fields: %v", request)
			}
			if r.Header.Get("Authorization") != "" {
				t.Error("exchange should use the subject token in the body")
			}
			fmt.Fprintf(w, `{"access_token":"key-%d","expires_in":3600}`, attempt)
			return
		}

		switch r.Header.Get("Authorization") {
		case "Bearer key-1":
			t.Setenv("TEST_SUBJECT_TOKEN", "subject-two")
			w.WriteHeader(http.StatusUnauthorized)
		case "Bearer key-2":
			fmt.Fprint(w, `{"ok":true}`)
		default:
			t.Error("request used unexpected authorization")
			w.WriteHeader(http.StatusUnauthorized)
		}
	}))
	defer server.Close()

	client, err := NewClient(WithBaseURL(server.URL), WithWorkloadIdentity(WorkloadIdentity{
		Provider: EnvTokenProvider("TEST_SUBJECT_TOKEN", "jwt"), Audience: "example",
	}))
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	for _, instance := range []*Client{client, client.MustWithOptions(WithDefaultHeader("X-Example", "true"))} {
		result, err := instance.Get(context.Background(), "/models")
		if err != nil || result["ok"] != true {
			t.Fatalf("unexpected result %+v: %v", result, err)
		}
	}
	if got := exchanges.Load(); got != 2 {
		t.Fatalf("got %d token exchanges, want 2", got)
	}
}

func TestWorkloadIdentityEndpointPrecedence(t *testing.T) {
	id := WorkloadIdentity{Provider: EnvTokenProvider("TEST_SUBJECT", "jwt")}
	c, err := NewClient(WithWorkloadIdentity(id))
	if err != nil || c.workloadIdentity.endpoint != "https://api.fireworks.ai/inference/v1/oauth/token" {
		t.Fatal("default exchange", err)
	}
	id.TokenExchangeURL = "https://identity.example.org/token"
	c, err = NewClient(WithWorkloadIdentity(id))
	if err != nil || c.workloadIdentity.endpoint != id.TokenExchangeURL {
		t.Fatal("identity override", err)
	}
	c, err = NewClient(WithTokenExchangeURL("https://override.example.org/token"), WithWorkloadIdentity(id))
	if err != nil || c.workloadIdentity.endpoint != "https://override.example.org/token" {
		t.Fatal("client override", err)
	}
	if _, err := NewClient(WithWorkloadIdentity(id), WithTokenExchangeURL("http://example.org/token")); err == nil {
		t.Fatal("accepted remote cleartext credential exchange")
	}
}

func TestWorkloadIdentitySelectorResolution(t *testing.T) {
	t.Setenv("FIREWORKS_ACCOUNT_ID", "env")
	id := WorkloadIdentity{Provider: EnvTokenProvider("TEST_SUBJECT", "jwt"), IdentityProviderID: "provider", ServiceAccountID: "accounts/other/users/alice"}
	c, err := NewClient(WithWorkloadIdentity(id), WithDefaultAccountID("default"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if c.workloadIdentity.config.IdentityProviderID != "accounts/other/workloadIdentityBindings/provider" || id.IdentityProviderID != "provider" {
		t.Fatal("sibling selector qualification")
	}
	id.AccountID = "bad/path"
	if _, err := NewClient(WithWorkloadIdentity(id)); err == nil {
		t.Fatal("accepted qualified account id")
	}
	id.ServiceAccountID = "alice"
	id.AccountID = ""
	original, err := NewClient(WithWorkloadIdentity(id), WithDefaultAccountID("one"))
	if err != nil {
		t.Fatal(err)
	}
	defer original.Close()
	clone, err := original.WithOptions(WithDefaultAccountID("two"))
	if err != nil {
		t.Fatal(err)
	}
	defer clone.Close()
	if original.workloadIdentity.config.ServiceAccountID != "accounts/one/users/alice" || clone.workloadIdentity.config.ServiceAccountID != "accounts/two/users/alice" {
		t.Fatal("account change did not requalify bare selectors independently")
	}
	id.AccountID = "explicit"
	if err := id.qualifySelectors("default"); err != nil || id.ServiceAccountID != "accounts/explicit/users/alice" {
		t.Fatal(id.ServiceAccountID, err)
	}
}
