# Source and trust boundary

- Production implementation inspected at PR #14362 head `ab46793ed42b328f08cb5efc52219beb8362e80f`.
- Production source: `research/symthaea-gamebench-v0-1/src/hidden_mechanics.rs`, Git blob `e9977e403e65a1f9d8a0d9eece89221c1c4ac11f`.
- Production crate exports public F6 data types from `research/symthaea-gamebench-v0-1/src/lib.rs`.

The reference duplicates the finite transition specification intentionally and shares only public data types. It does not share production transition code. Differential agreement can establish consistency between the two implementations over the enumerated finite domain; it cannot establish that either implementation matches a physical environment.
