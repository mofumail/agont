package agent

import (
	"math"
	"testing"
)

func TestEvalArithmetic(t *testing.T) {
	cases := []struct {
		in   string
		want float64
	}{
		{"1 + 2", 3},
		{"2 * 3 + 4", 10},
		{"2 + 3 * 4", 14},
		{"(2 + 3) * 4", 20},
		{"10 / 4", 2.5},
		{"-5 + 2", -3},
		{"3 * (4 + 2) / 1.5", 12},
		{"  .5 + .25 ", 0.75},
	}
	for _, c := range cases {
		got, err := evalArithmetic(c.in)
		if err != nil {
			t.Errorf("evalArithmetic(%q) errored: %v", c.in, err)
			continue
		}
		if math.Abs(got-c.want) > 1e-9 {
			t.Errorf("evalArithmetic(%q) = %v, want %v", c.in, got, c.want)
		}
	}
}

func TestEvalArithmeticErrors(t *testing.T) {
	for _, in := range []string{"1 +", "2 / 0", "abc", "(1 + 2", "1 2"} {
		if _, err := evalArithmetic(in); err == nil {
			t.Errorf("evalArithmetic(%q) = nil error, want error", in)
		}
	}
}
