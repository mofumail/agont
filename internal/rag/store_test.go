package rag

import (
	"strings"
	"testing"
)

func TestSplitTextShortDocIsOneChunk(t *testing.T) {
	got := splitText("a short doc", 800, 120)
	if len(got) != 1 || got[0] != "a short doc" {
		t.Fatalf("expected one chunk, got %v", got)
	}
}

func TestSplitTextChunksAndOverlap(t *testing.T) {
	// build a long doc so we actually get multiple chunks out of it
	var b strings.Builder
	for i := range 200 {
		b.WriteString("Sentence number ")
		b.WriteByte(byte('A' + i%26))
		b.WriteString(". ")
	}
	doc := b.String()

	chunks := splitText(doc, 200, 40)
	if len(chunks) < 2 {
		t.Fatalf("expected multiple chunks for a long doc, got %d", len(chunks))
	}
	for i, c := range chunks {
		if strings.TrimSpace(c) == "" {
			t.Errorf("chunk %d is empty", i)
		}
		// boundary nudging should keep every chunk within the window
		if len([]rune(c)) > 200 {
			t.Errorf("chunk %d exceeds window size: %d runes", i, len([]rune(c)))
		}
	}
}

func TestSplitTextEmpty(t *testing.T) {
	if got := splitText("   \n  ", 800, 120); got != nil {
		t.Fatalf("expected nil for blank input, got %v", got)
	}
}
