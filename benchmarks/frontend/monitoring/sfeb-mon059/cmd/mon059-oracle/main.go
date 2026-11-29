package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"runtime"

	"github.com/Luminous-Dynamics/symthaea/benchmarks/frontend/monitoring/sfeb-mon059/oracle"
)

func main() {
	var input io.Reader = os.Stdin
	if len(os.Args) > 2 {
		fmt.Fprintln(os.Stderr, "usage: mon059-oracle [input.json]")
		os.Exit(64)
	}
	if len(os.Args) == 2 {
		file, err := os.Open(os.Args[1])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(66)
		}
		defer file.Close()
		input = file
	}
	data, err := io.ReadAll(input)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(74)
	}
	inputDigest := oracle.RawInputDigest(data)
	in, err := oracle.DecodeStrict(data)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(65)
	}
	// The decoded input owns its strings/slices. Release the raw JSON buffer
	// before allocating evaluator indexes for million-record captures.
	data = nil
	runtime.GC()
	result := oracle.EvaluateWithInputDigest(in, inputDigest)
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(result); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(74)
	}
	if result.Disposition != oracle.Qualified {
		os.Exit(2)
	}
}
