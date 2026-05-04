"# sep4_antifrod_rust" 

..start install..
rustup target add + musl-tools

..build rust command (mini binanary):..
cargo build --release --target x86_64-unknown-linux-musl

..cargo.toml..
[target.x86_64-unknown-linux-musl]
linker = "x86_64-linux-musl-gcc"