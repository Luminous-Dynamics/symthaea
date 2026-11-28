package main

import("encoding/json";"fmt";"io";"os";"luminousdynamics.org/mon057/bundle")
func main(){b,e:=io.ReadAll(os.Stdin);if e!=nil{fail(e)};var in bundle.Input;if e=json.Unmarshal(b,&in);e!=nil{fail(fmt.Errorf("decode input: %w",e))};r:=bundle.Evaluate(in);out:=json.NewEncoder(os.Stdout);out.SetIndent("","  ");if e=out.Encode(r);e!=nil{fail(e)};if r.Disposition!=bundle.Qualified{os.Exit(2)}}
func fail(e error){fmt.Fprintln(os.Stderr,e);os.Exit(1)}
