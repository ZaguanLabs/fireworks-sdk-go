package tito

import (
	"container/list"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
)

const maxPromptPrefixEntryBytes = 4 << 20
const maxPromptPrefixCacheBytes = 64 << 20

// PromptToken records a token ID and its start and end byte offsets in the
// text passed to EncodePrompt.
type PromptToken struct {
	ID    int
	Start int
	End   int
}

// PromptPrefixRenderer optionally reuses tokens across full-history renders.
// RenderConversationText followed by EncodePrompt must produce exactly the
// same IDs as RenderConversationTokens, without inserting special tokens.
// PromptPrefixBoundaries must contain only indivisible, unnormalized special
// tokens that isolate tokenization on either side of the boundary.
type PromptPrefixRenderer interface {
	RenderConversationText(ChatRequest) (string, error)
	EncodePrompt(string) ([]PromptToken, error)
	PromptPrefixBoundaries() map[int]string
}

type promptPrefixEntry struct {
	key        uint64
	contract   string
	text       string
	tokens     []int
	boundaries []promptBoundary
	size       int
}

type promptBoundary struct {
	index int
	start int
	end   int
}

type promptPrefixCache struct {
	mu      sync.Mutex
	entries map[uint64]*list.Element
	recency list.List
	bytes   int
}

var promptPrefixKeys atomic.Uint64
var promptPrefixes = promptPrefixCache{entries: make(map[uint64]*list.Element)}

func (c *promptPrefixCache) get(key uint64) *promptPrefixEntry {
	c.mu.Lock()
	defer c.mu.Unlock()
	if entry := c.entries[key]; entry != nil {
		c.recency.MoveToFront(entry)
		return entry.Value.(*promptPrefixEntry)
	}
	return nil
}

func (c *promptPrefixCache) put(key uint64, entry *promptPrefixEntry) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if previous := c.entries[key]; previous != nil {
		c.remove(previous)
	}
	if entry == nil || entry.size > maxPromptPrefixEntryBytes {
		return
	}
	for c.bytes+entry.size > maxPromptPrefixCacheBytes {
		c.remove(c.recency.Back())
	}
	c.entries[key] = c.recency.PushFront(entry)
	c.bytes += entry.size
}

func (c *promptPrefixCache) remove(element *list.Element) {
	entry := element.Value.(*promptPrefixEntry)
	delete(c.entries, entry.key)
	c.recency.Remove(element)
	c.bytes -= entry.size
}

func (s *Sidecar) renderFullPrompt(t *trajectory, request ChatRequest, contract string) ([]int, error) {
	renderer, ok := s.renderer.(PromptPrefixRenderer)
	if !ok {
		return s.renderer.RenderConversationTokens(request)
	}
	special := renderer.PromptPrefixBoundaries()
	if len(special) == 0 {
		return s.renderer.RenderConversationTokens(request)
	}
	text, err := renderer.RenderConversationText(request)
	if err != nil {
		return nil, err
	}
	previous := promptPrefixes.get(t.promptPrefixKey)
	entry, err := encodePromptPrefix(renderer.EncodePrompt, special, text, contract, previous)
	if err != nil {
		return nil, err
	}
	if len(entry.tokens) > s.options.MaxContextTokens || len(entry.boundaries) == 0 {
		promptPrefixes.put(t.promptPrefixKey, nil)
		return entry.tokens, nil
	}
	entry.key = t.promptPrefixKey
	promptPrefixes.put(t.promptPrefixKey, entry)
	return slices.Clone(entry.tokens), nil
}

func encodePromptPrefix(encode func(string) ([]PromptToken, error), special map[int]string, text, contract string, previous *promptPrefixEntry) (*promptPrefixEntry, error) {
	offset, count := 0, 0
	var retained []promptBoundary
	if previous != nil && previous.contract == contract {
		common := commonTextPrefix(previous.text, text)
		for index := len(previous.boundaries) - 1; index >= 0; index-- {
			boundary := previous.boundaries[index]
			literal := special[previous.tokens[boundary.index]]
			if boundary.start > 0 && boundary.end <= common && literal != "" && text[boundary.start:boundary.end] == literal {
				offset, count = boundary.start, boundary.index
				retained = previous.boundaries[:index]
				break
			}
		}
	}
	suffix, err := encode(text[offset:])
	if offset != 0 && (err != nil || len(suffix) == 0 || suffix[0].ID != previous.tokens[count] ||
		suffix[0].Start != 0 || suffix[0].End != len(special[suffix[0].ID])) {
		return encodePromptPrefix(encode, special, text, contract, nil)
	}
	if err != nil {
		return nil, err
	}
	result := &promptPrefixEntry{contract: contract, text: text, tokens: make([]int, count+len(suffix))}
	result.boundaries = append(result.boundaries, retained...)
	if count != 0 {
		copy(result.tokens, previous.tokens[:count])
	}
	for index, token := range suffix {
		if token.Start < 0 || token.End < token.Start || token.End > len(text)-offset {
			return nil, fmt.Errorf("renderer returned invalid prompt token offsets")
		}
		result.tokens[count+index] = token.ID
		literal := special[token.ID]
		if literal != "" && token.End-token.Start == len(literal) && text[offset+token.Start:offset+token.End] == literal {
			result.boundaries = append(result.boundaries, promptBoundary{count + index, offset + token.Start, offset + token.End})
		}
	}
	result.size = len(result.text) + len(contract) + cap(result.tokens)*8 + cap(result.boundaries)*24 + 128
	if result.size <= maxPromptPrefixEntryBytes {
		result.text = strings.Clone(result.text)
	}
	return result, nil
}

func commonTextPrefix(first, second string) int {
	if len(first) > len(second) {
		first, second = second, first
	}
	if strings.HasPrefix(second, first) {
		return len(first)
	}
	low, high := 0, len(first)
	for low < high {
		mid := low + (high-low+1)/2
		if first[low:mid] == second[low:mid] {
			low = mid
		} else {
			high = mid - 1
		}
	}
	return low
}
