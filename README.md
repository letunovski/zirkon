# zirkon

inference engine for large MoE models on CPU-only servers. 

## run

    cargo build --release
    ./target/release/zrun model.gguf --prompt "..."
    ./target/release/zserve model.gguf [port] [threads]

apache-2.0
