# hotset-capture

Records routing traces from llama.cpp.

This crate is one part of [hotset](https://github.com/Hajjar-Software/hotset),
profile-guided expert placement for Mixture-of-Experts inference on
machines that cannot hold the whole model. To use hotset, install the
[`hotset`](https://crates.io/crates/hotset) command-line tool or the
[Python package](https://pypi.org/project/hotset/); depend on this crate to
build on this part directly.

The `llama` feature adds the driver that runs a model through llama.cpp;
it builds llama.cpp from source and needs CMake, a C++ compiler and
libclang.

- API reference: <https://docs.rs/hotset-capture>
- Documentation: <https://hajjar-software.github.io/hotset/>

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your
option.
