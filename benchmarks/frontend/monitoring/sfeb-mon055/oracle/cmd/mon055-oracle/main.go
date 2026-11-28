package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"

	"luminousdynamics.org/mon055/oracle"
)

func main() {
	data,err:=io.ReadAll(os.Stdin); if err!=nil { fail(err) }
	var input recovery.Input
	if err:=json.Unmarshal(data,&input); err!=nil { fail(fmt.Errorf("decode input: %w",err)) }
	result:=recovery.Evaluate(input)
	enc:=json.NewEncoder(os.Stdout); enc.SetIndent("","  ")
	if err:=enc.Encode(result); err!=nil { fail(err) }
	if result.Disposition!=recovery.Qualified { os.Exit(2) }
}
func fail(err error) { fmt.Fprintln(os.Stderr,err); os.Exit(1) }
