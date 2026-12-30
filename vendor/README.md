# Vendor Directory

This directory is reserved for embedded third-party renderer cores, such as a
standalone Cycles build, that are linked through the isolated FFI boundary in
`crates/rastr-backend`.

Renderer sources may be vendored here directly or added as git submodules. Keep
license and provenance information alongside any vendored code, and do not
introduce build-time network fetches or ad-hoc glue scripts as substitutes for a
proper submodule or vendored source tree.
