# XAS viewer in Rust

Planned, not built. This folder will hold a viewer of `.xas` files as a
native program: Rust, egui for the window, wgpu for the lanes, and one
executable file with no Python beside it.

- **What it does** is in [the specification](../spec/README.md), which
  it shares with the other viewers.
- **How it is to be built**, in what order, and what has been measured
  so far, is in [PLAN.md](PLAN.md). Start there.

Nothing here can be run yet. The commands below are the ones the plan
sets up in its first milestone:

```
cargo test --workspace                           # conformance tests
cargo run --release -p viewer -- Track.mp3       # finds Track.xas beside it
cargo run --release -p viewer -- --list-devices
```

The stable Rust toolchain is needed to build.
