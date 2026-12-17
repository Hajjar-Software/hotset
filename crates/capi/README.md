# hotset-capi

C ABI over the hotset runtime.

This crate is one part of [hotset](https://github.com/Hajjar-Software/hotset),
profile-guided expert placement for Mixture-of-Experts inference on
machines that cannot hold the whole model. To use hotset, install the
[`hotset`](https://crates.io/crates/hotset) command-line tool or the
[Python package](https://pypi.org/project/hotset/); depend on this crate to
build on its C API directly.

Builds a shared library (`cdylib`) with the C functions engines call;
see the [C API guide](https://hajjar-software.github.io/hotset/c-api.html).

- API reference: <https://docs.rs/hotset-capi>
- Documentation: <https://hajjar-software.github.io/hotset/>

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your
option.
