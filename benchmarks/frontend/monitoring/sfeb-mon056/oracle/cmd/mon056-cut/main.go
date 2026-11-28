package main
import ("encoding/json";"fmt";"io";"os";"luminousdynamics.org/mon056/oracle")
func main(){data,err:=io.ReadAll(os.Stdin);if err!=nil{fail(err)};var in cut.Input;if err=json.Unmarshal(data,&in);err!=nil{fail(fmt.Errorf("decode input: %w",err))};r:=cut.Evaluate(in);enc:=json.NewEncoder(os.Stdout);enc.SetIndent("","  ");if err=enc.Encode(r);err!=nil{fail(err)};if r.Disposition!=cut.Qualified{os.Exit(2)}}
func fail(err error){fmt.Fprintln(os.Stderr,err);os.Exit(1)}
