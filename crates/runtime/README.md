# hotset-runtime

Keeps experts resident across VRAM, RAM and SSD for an inference engine.

This crate is one part of [hotset](https://github.com/Hajjar-Software/hotset),
profile-guided expert placement for Mixture-of-Experts inference on
machines that cannot hold the whole model. To use hotset, install the
[`hotset`](https://crates.io/crates/hotset) command-line tool or the
[Python package](https://pypi.org/project/hotset/); depend on this crate to
build on this part directly.

- API reference: <https://docs.rs/hotset-runtime>
- Documentation: <https://hajjar-software.github.io/hotset/>

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your
option.
