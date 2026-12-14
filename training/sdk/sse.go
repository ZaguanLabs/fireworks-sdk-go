package sdk

import (
	"bufio"
	"bytes"
	"io"
	"strings"
)

type SSETruncationError struct {
	Message string
}

func (e *SSETruncationError) Error() string {
	if e.Message != "" {
		return e.Message
	}
	return "server closed the SSE completion stream mid-generation"
}

type SSEEvent struct {
	Data  string
	Event string
}

type SSEDecoder struct {
	event string
	data  []string
}

func NewSSEDecoder() *SSEDecoder {
	return &SSEDecoder{}
}

func (d *SSEDecoder) Decode(reader io.Reader) ([]SSEEvent, error) {
	var events []SSEEvent
	stream := newSSEEventReader(reader, d)
	for {
		event, err := stream.next()
		if err == io.EOF {
			return events, nil
		}
		if err != nil {
			return nil, err
		}
		events = append(events, event)
	}
}

type sseEventReader struct {
	scanner *bufio.Scanner
	decoder *SSEDecoder
}

func newSSEEventReader(reader io.Reader, decoder *SSEDecoder) sseEventReader {
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	scanner.Split(scanSSELine)
	return sseEventReader{scanner: scanner, decoder: decoder}
}

func (r sseEventReader) next() (SSEEvent, error) {
	for r.scanner.Scan() {
		if event, ok := r.decoder.DecodeLine(r.scanner.Text()); ok {
			return event, nil
		}
	}
	if err := r.scanner.Err(); err != nil {
		return SSEEvent{}, err
	}
	return SSEEvent{}, io.EOF
}

func scanSSELine(data []byte, atEOF bool) (int, []byte, error) {
	i := bytes.IndexAny(data, "\r\n")
	if i < 0 {
		return bufio.ScanLines(data, atEOF)
	}
	if data[i] == '\n' {
		return i + 1, data[:i], nil
	}
	if i+1 == len(data) && !atEOF {
		return 0, nil, nil
	}
	end := i + 1
	if end < len(data) && data[end] == '\n' {
		end++
	}
	return end, data[:i], nil
}

func (d *SSEDecoder) DecodeLine(line string) (SSEEvent, bool) {
	line = strings.TrimSuffix(line, "\r")
	if line == "" {
		if len(d.data) == 0 && d.event == "" {
			return SSEEvent{}, false
		}
		event := SSEEvent{Data: strings.Join(d.data, "\n"), Event: d.event}
		d.data = nil
		d.event = ""
		return event, true
	}
	if strings.HasPrefix(line, ":") {
		return SSEEvent{}, false
	}

	field, value, ok := strings.Cut(line, ":")
	if !ok {
		value = ""
	}
	if strings.HasPrefix(value, " ") {
		value = value[1:]
	}

	switch field {
	case "data":
		d.data = append(d.data, value)
	case "event":
		d.event = value
	}
	return SSEEvent{}, false
}
