# Tools

Debugging and inspection tools for development.

## symthaea-inspect

Interactive debugger for consciousness traces.

### Usage

    # Build
    cargo build -p symthaea-inspect

    # Run with trace file
    ./target/debug/symthaea-inspect trace.json

### Features

- Visualize consciousness graph evolution
- Inspect Φ values over time
- Debug brain subsystem messages
- Trace HDC vector operations

## trace-schema-v1.json

JSON schema for trace file format. Used by symthaea-inspect and other analysis tools.

## Research reference tools

### shared_grammar_reference

Finite, exact-rational known-answer lane for [SCI-GRAMMAR-001](https://github.com/Luminous-Dynamics/symthaea/issues/8919). It tests shared operator-grammar compression, held-out composition, heterogeneous-world rejection, candidate-support failure, and non-identifiability. It is not a scalable grammar learner or a physical-theory claim.

Run its standard-library-only checks from the package directory:

    cd tools/shared_grammar_reference
    python -m unittest -v test_shared_grammar_reference.py
    python shared_grammar_reference.py --out reference-result-v0.1.json
