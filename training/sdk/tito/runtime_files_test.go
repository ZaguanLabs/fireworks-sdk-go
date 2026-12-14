package tito

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestIsolatedRuntimeFiles(t *testing.T) {
	files, err := RuntimeFiles("../../..")
	if err != nil {
		t.Fatal(err)
	}
	dest := t.TempDir()
	for name, data := range files {
		if !filepath.IsLocal(name) || strings.HasSuffix(name, "_test.go") || strings.HasPrefix(name, "docs/") {
			t.Fatal(name)
		}
		path := filepath.Join(dest, name)
		if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	if !testing.Short() {
		cmd := exec.Command("go", "build", "-mod=readonly", "./training/sdk/tito")
		cmd.Dir = dest
		cmd.Env = append(os.Environ(), "GOWORK=off", "GOPROXY=off", "CGO_ENABLED=0")
		if output, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("isolated build: %v: %s", err, output)
		}
	}
	target := filepath.Join(dest, "go.mod")
	if err := os.Rename(target, target+".real"); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target+".real", target); err != nil {
		t.Skip(err)
	}
	if _, err := RuntimeFiles(dest); err == nil {
		t.Fatal("followed a symlink")
	}
}
