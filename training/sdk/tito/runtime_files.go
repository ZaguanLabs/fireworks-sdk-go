package tito

import (
	_ "embed"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// Only ship the SDK's runtime packages, embedded tokenizer and notices.
//
//go:embed runtime_files.txt
var runtimeManifest string

// RuntimeFiles returns module-relative paths and bytes for an isolated sidecar
// build. Pass the root of this Go SDK version. The destination needs Go and the
// dependencies pinned by go.mod. The caller supplies its own sampler and renderer.
func RuntimeFiles(moduleRoot string) (map[string][]byte, error) {
	files := map[string][]byte{}
	for _, name := range strings.Fields(runtimeManifest) {
		current := moduleRoot
		parts := strings.Split(name, "/")
		for i, part := range parts {
			current = filepath.Join(current, part)
			info, err := os.Lstat(current)
			if err != nil {
				return nil, err
			}
			if i < len(parts)-1 && !info.IsDir() || i == len(parts)-1 && !info.Mode().IsRegular() {
				return nil, fmt.Errorf("expected a regular TITO runtime file with no symlinks: %s", name)
			}
		}
		data, err := os.ReadFile(current)
		if err != nil {
			return nil, err
		}
		files[name] = data
	}
	return files, nil
}

// RuntimeFiles exposes the same export through an existing sidecar.
func (*Sidecar) RuntimeFiles(moduleRoot string) (map[string][]byte, error) {
	return RuntimeFiles(moduleRoot)
}
